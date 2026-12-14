//! Thin composition root and CLI entrypoint for `audex.exe`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use audex_audio::StubAudioCapture;
use audex_core::cache::rebuild_model_cache;
use audex_core::config::{AppConfig, CONFIG_FILE_NAME};
use audex_core::migrations::MigrationRunner;
use audex_core::ports::run_pipeline_step;
use audex_inference::StubSpeechRecognizer;
use audex_ui::WarpSubtitleRenderer;
use directories::ProjectDirs;
use tracing::info;
use tracing_subscriber::EnvFilter;

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];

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

fn parse_args<I>(args: I) -> Result<CliOptions>
where
    I: IntoIterator<Item = String>,
{
    let mut opts = CliOptions::default();
    let mut iter = args.into_iter().skip(1);

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--version" => opts.action = CliAction::Version,
            "--migrate" => opts.action = CliAction::Migrate,
            "--rebuild-cache" => opts.action = CliAction::RebuildCache,
            "--smoke" => opts.action = CliAction::Smoke,
            "--config-dir" => {
                let value = iter
                    .next()
                    .context("missing path argument after --config-dir")?;
                opts.config_dir = Some(PathBuf::from(value));
            }
            "--cache-dir" => {
                let value = iter
                    .next()
                    .context("missing path argument after --cache-dir")?;
                opts.cache_dir = Some(PathBuf::from(value));
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    Ok(opts)
}

fn resolve_dirs(opts: &CliOptions) -> Result<(PathBuf, PathBuf)> {
    let project_dirs = ProjectDirs::from("", "", "Audex")
        .context("failed to resolve Windows application directories")?;

    let config_dir = opts
        .config_dir
        .clone()
        .unwrap_or_else(|| project_dirs.config_dir().to_path_buf());
    let cache_dir = opts
        .cache_dir
        .clone()
        .unwrap_or_else(|| project_dirs.cache_dir().join("models"));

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

    let config = AppConfig::load_from_file(&config_dir.join(CONFIG_FILE_NAME))
        .context("config load failed during smoke check")?;
    config.validate().context("config validation failed")?;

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
