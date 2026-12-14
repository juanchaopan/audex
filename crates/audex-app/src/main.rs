//! Thin composition root and CLI entrypoint for `audex.exe`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use audex_audio::StubAudioCapture;
use audex_core::cache::rebuild_model_cache;
use audex_core::config::{AppConfig, CONFIG_FILE_NAME};
use audex_core::migrations::MigrationRunner;
use audex_core::ports::run_pipeline_step;
use audex_inference::StubSpeechRecognizer;
use audex_ui::{PNG_MAGIC, WarpSubtitleRenderer};
use directories::BaseDirs;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum CliAction {
    #[default]
    Run,
    Version,
    Migrate,
    RebuildCache,
    Smoke,
}

#[derive(Debug, Default)]
struct CliOptions {
    action: CliAction,
    config_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
}

fn set_action(current: &mut Option<CliAction>, next: CliAction, flag: &str) -> Result<()> {
    if current.is_some() {
        bail!("conflicting action flag '{flag}': specify at most one action mode");
    }
    *current = Some(next);
    Ok(())
}

fn parse_dir_arg(flag: &str, iter: &mut impl Iterator<Item = String>) -> Result<PathBuf> {
    let value = iter
        .next()
        .with_context(|| format!("missing path argument after {flag}"))?;
    if value.is_empty() || value.starts_with("--") {
        bail!("invalid path argument for {flag}: '{value}'");
    }
    Ok(PathBuf::from(value))
}

fn parse_args<I>(args: I) -> Result<CliOptions>
where
    I: IntoIterator<Item = String>,
{
    let mut action: Option<CliAction> = None;
    let mut config_dir: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut iter = args.into_iter().skip(1);

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--version" => set_action(&mut action, CliAction::Version, "--version")?,
            "--migrate" => set_action(&mut action, CliAction::Migrate, "--migrate")?,
            "--rebuild-cache" => {
                set_action(&mut action, CliAction::RebuildCache, "--rebuild-cache")?;
            }
            "--smoke" => set_action(&mut action, CliAction::Smoke, "--smoke")?,
            "--config-dir" => config_dir = Some(parse_dir_arg("--config-dir", &mut iter)?),
            "--cache-dir" => cache_dir = Some(parse_dir_arg("--cache-dir", &mut iter)?),
            other => bail!("unknown argument: {other}"),
        }
    }

    Ok(CliOptions {
        action: action.unwrap_or_default(),
        config_dir,
        cache_dir,
    })
}

fn resolve_dirs(opts: &CliOptions) -> Result<(PathBuf, PathBuf)> {
    if let (Some(config_dir), Some(cache_dir)) = (&opts.config_dir, &opts.cache_dir) {
        return Ok((config_dir.clone(), cache_dir.clone()));
    }

    let base_dirs = BaseDirs::new().context("failed to resolve Windows application directories")?;

    let config_dir = opts
        .config_dir
        .clone()
        .unwrap_or_else(|| base_dirs.config_dir().join("Audex"));
    let cache_dir = opts
        .cache_dir
        .clone()
        .unwrap_or_else(|| base_dirs.cache_dir().join("Audex").join("models"));

    Ok((config_dir, cache_dir))
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn run_smoke(config_dir: &Path) -> Result<()> {
    let report = MigrationRunner::default()
        .migrate_up(config_dir)
        .context("startup migration failed during smoke check")?;

    let _config = AppConfig::load_from_file(&config_dir.join(CONFIG_FILE_NAME))
        .context("config load failed during smoke check")?;

    let mut capture = StubAudioCapture::with_single_silent_frame("smoke-stub");
    let mut recognizer = StubSpeechRecognizer::default();
    let mut renderer = WarpSubtitleRenderer::new(480, 96);

    let chunk = run_pipeline_step(&mut capture, &mut recognizer, &mut renderer)
        .context("pipeline wiring step failed")?
        .context("stub pipeline produced no transcript chunk")?;

    let png = renderer
        .last_png()
        .context("WARP subtitle renderer produced no PNG output")?;
    if !png.starts_with(&PNG_MAGIC) {
        bail!("WARP subtitle renderer output did not start with PNG signature");
    }

    info!(
        schema_version = report.current_version,
        rendered_bytes = png.len(),
        sample_text = %chunk.text,
        "audex smoke check passed"
    );
    Ok(())
}

fn main() -> Result<()> {
    let opts = parse_args(std::env::args())?;

    if opts.action == CliAction::Version {
        println!("audex {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    init_tracing();
    let (config_dir, cache_dir) = resolve_dirs(&opts)?;

    match opts.action {
        CliAction::Version => unreachable!("handled before tracing initialization"),
        CliAction::Migrate => {
            let report = MigrationRunner::default()
                .migrate_up(&config_dir)
                .context("failed to run local config migrations")?;
            info!(
                schema_version = report.current_version,
                newly_applied = ?report.newly_applied,
                config_dir = %config_dir.display(),
                "migrations complete"
            );
            Ok(())
        }
        CliAction::RebuildCache => {
            let marker =
                rebuild_model_cache(&cache_dir).context("failed to rebuild model cache")?;
            info!(marker = %marker.display(), "model cache rebuilt");
            Ok(())
        }
        CliAction::Smoke => run_smoke(&config_dir),
        CliAction::Run => {
            let report = MigrationRunner::default()
                .migrate_up(&config_dir)
                .context("failed to run startup migrations")?;
            let _config = AppConfig::load_from_file(&config_dir.join(CONFIG_FILE_NAME))
                .context("failed to load configuration")?;

            println!(
                "audex {} (skeleton ready; schema v{})",
                env!("CARGO_PKG_VERSION"),
                report.current_version
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_args(slice: &[&str]) -> Vec<String> {
        slice.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_args_rejects_conflicting_actions() {
        let err = parse_args(to_args(&["audex", "--smoke", "--migrate"]))
            .expect_err("must reject conflicting action flags");
        assert!(err.to_string().contains("conflicting action flag"));
    }

    #[test]
    fn parse_args_rejects_missing_empty_or_flag_dir_values() {
        for args in [
            vec!["audex", "--config-dir"],
            vec!["audex", "--config-dir", ""],
            vec!["audex", "--config-dir", "--smoke"],
            vec!["audex", "--cache-dir"],
            vec!["audex", "--cache-dir", ""],
            vec!["audex", "--cache-dir", "--migrate"],
        ] {
            assert!(
                parse_args(to_args(&args)).is_err(),
                "expected failure for args {args:?}"
            );
        }
    }

    #[test]
    fn resolve_dirs_uses_architecture_defaults_and_explicit_overrides() {
        let explicit = CliOptions {
            action: CliAction::Run,
            config_dir: Some(PathBuf::from("C:\\Custom\\Config")),
            cache_dir: Some(PathBuf::from("C:\\Custom\\Models")),
        };
        let (cfg, cache) = resolve_dirs(&explicit).expect("explicit dirs");
        assert_eq!(cfg, PathBuf::from("C:\\Custom\\Config"));
        assert_eq!(cache, PathBuf::from("C:\\Custom\\Models"));

        let defaults = CliOptions::default();
        let (def_cfg, def_cache) = resolve_dirs(&defaults).expect("default dirs");
        assert_eq!(def_cfg.file_name().and_then(|n| n.to_str()), Some("Audex"));
        assert_eq!(
            def_cache.file_name().and_then(|n| n.to_str()),
            Some("models")
        );
        assert_eq!(
            def_cache
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str()),
            Some("Audex")
        );
    }
}
