//! Spike #3 Rust `ort` 2.0 probe:
//! 1. Verifies dynamic loading of ONNX Runtime on Windows x64 across CPU, DirectML, and CUDA EPs.
//! 2. Benchmarks Silero VAD v6.3 (onset latency, idle RAM WorkingSet, idle CPU% over sustained silence).
//! 3. Verifies VRAM release back to baseline (~0 MB delta) when dropping an `ort::session::Session`.
//! 4. Benchmarks a zero-VRAM pure-Rust extractive filename summarizer across multilingual meeting transcripts.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use ndarray::{Array1, Array2, Array3};
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::value::Tensor;
use windows::Win32::Foundation::FILETIME;
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};

fn process_working_set_mb() -> f64 {
    // SAFETY: GetCurrentProcess returns a valid pseudo-handle and PROCESS_MEMORY_COUNTERS is zero-initialized POD.
    unsafe {
        let mut pmc = PROCESS_MEMORY_COUNTERS::default();
        let ok = GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut pmc,
            std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        );
        if ok.is_ok() {
            pmc.WorkingSetSize as f64 / (1024.0 * 1024.0)
        } else {
            0.0
        }
    }
}

fn filetime_to_secs(ft: FILETIME) -> f64 {
    let ticks = ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64);
    ticks as f64 * 1e-7
}

fn process_cpu_secs() -> f64 {
    // SAFETY: GetCurrentProcess returns a valid pseudo-handle and FILETIME outputs are valid stack pointers.
    unsafe {
        let mut creation = FILETIME::default();
        let mut exit = FILETIME::default();
        let mut kernel = FILETIME::default();
        let mut user = FILETIME::default();
        if GetProcessTimes(
            GetCurrentProcess(),
            &mut creation,
            &mut exit,
            &mut kernel,
            &mut user,
        )
        .is_ok()
        {
            filetime_to_secs(kernel) + filetime_to_secs(user)
        } else {
            0.0
        }
    }
}

fn query_process_vram_mb() -> Option<f64> {
    let pid = std::process::id().to_string();
    let out = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut total = 0.0;
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() == 2 && parts[0] == pid {
            if let Ok(mb) = parts[1].parse::<f64>() {
                total += mb;
            }
        }
    }
    Some(total)
}

fn query_gpu_total_used_vram_mb() -> Option<f64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .and_then(|s| s.trim().parse::<f64>().ok())
}

fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    if buf.len() < 44 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
        bail!("Unsupported WAV header in {}", path.display());
    }
    let mut pos = 12usize;
    let mut channels = 1u16;
    let mut bits_per_sample = 16u16;
    let mut audio_fmt = 1u16;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= buf.len() {
        let chunk_id = &buf[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into()?) as usize;
        let payload_start = pos + 8;
        let payload_end = (payload_start + chunk_size).min(buf.len());
        if chunk_id == b"fmt " && chunk_size >= 16 {
            audio_fmt = u16::from_le_bytes(buf[payload_start..payload_start + 2].try_into()?);
            channels = u16::from_le_bytes(buf[payload_start + 2..payload_start + 4].try_into()?);
            bits_per_sample =
                u16::from_le_bytes(buf[payload_start + 14..payload_start + 16].try_into()?);
        } else if chunk_id == b"data" {
            data = Some(&buf[payload_start..payload_end]);
            break;
        }
        pos = payload_start + chunk_size + (chunk_size % 2);
    }
    let raw = data.context("WAV missing data chunk")?;
    let ch = channels.max(1) as usize;
    let mut samples = Vec::new();
    match (audio_fmt, bits_per_sample) {
        (1, 16) => {
            for frame in raw.chunks_exact(2 * ch) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]);
                    acc += s as f32 / 32768.0;
                }
                samples.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            for frame in raw.chunks_exact(4 * ch) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes(frame[4 * c..4 * c + 4].try_into()?);
                    acc += s;
                }
                samples.push(acc / ch as f32);
            }
        }
        _ => bail!("Unsupported WAV format={audio_fmt} bits={bits_per_sample}"),
    }
    Ok(samples)
}

fn init_ort_dynamic(dylib_path: Option<&str>) -> Result<Environment> {
    let env = if let Some(p) = dylib_path {
        let path = PathBuf::from(p);
        if let Some(dir) = path.parent() {
            let dml = dir.join("DirectML.dll");
            if dml.exists() {
                let _ = ort::util::preload_dylib(&dml);
            }
        }
        ort::init_from(&path)
            .map_err(|e| anyhow!("ort::init_from({}): {e}", path.display()))?
            .build()
            .map_err(|e| anyhow!("ort env build: {e}"))?
    } else {
        ort::init()
            .build()
            .map_err(|e| anyhow!("ort env build: {e}"))?
    };
    Ok(env)
}

fn build_session(env: &Environment, model_path: &Path, ep_name: &str) -> Result<Session> {
    let mut builder = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
    match ep_name {
        "cpu" => {
            builder = builder
                .with_intra_threads(1)
                .map_err(|e| anyhow!("{e}"))?
                .with_inter_threads(1)
                .map_err(|e| anyhow!("{e}"))?
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|e| anyhow!("{e}"))?
                .with_config_entry("session.inter_op.allow_spinning", "0")
                .map_err(|e| anyhow!("{e}"))?;
        }
        "cuda" => {
            builder = builder
                .with_execution_providers([ep::CUDA::default().build().error_on_failure()])
                .map_err(|e| anyhow!("{e}"))?;
        }
        "directml" => {
            builder = builder
                .with_parallel_execution(false)
                .map_err(|e| anyhow!("{e}"))?
                .with_memory_pattern(false)
                .map_err(|e| anyhow!("{e}"))?
                .with_execution_providers([ep::DirectML::default().build().error_on_failure()])
                .map_err(|e| anyhow!("{e}"))?;
        }
        other => bail!("Unknown EP: {other}"),
    }
    let session = builder
        .commit_from_file(model_path)
        .map_err(|e| anyhow!("{e}"))?;
    Ok(session)
}

fn run_vad_bench(
    env: &Environment,
    model_path: &Path,
    wav_path: &Path,
    ep_name: &str,
    idle_secs: u64,
) -> Result<()> {
    let ram_before = process_working_set_mb();
    let t_load = Instant::now();
    let mut session = build_session(env, model_path, ep_name)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let ram_loaded = process_working_set_mb();

    let inputs: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
    let outputs: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
    println!("VAD model inputs={inputs:?} outputs={outputs:?}");

    let samples = read_wav_16k_mono(wav_path)?;
    // Prepend 1.0 s of silence before speech to measure exact onset latency from speech start.
    let prefix_silence_samples = 16000usize;
    let mut stream = vec![0.0f32; prefix_silence_samples];
    // Find first sample in wav exceeding -35 dBFS (~0.018) as true acoustic speech onset.
    let wav_speech_idx = samples
        .iter()
        .position(|&s| s.abs() > 0.018)
        .unwrap_or(0);
    let true_onset_sample = prefix_silence_samples + wav_speech_idx;
    stream.extend_from_slice(&samples);

    let chunk_size = 512usize; // 32 ms at 16 kHz (Silero v5/v6 standard frame)
    let context_size = 64usize;
    let mut context = vec![0.0f32; context_size];
    let mut state = Array3::<f32>::zeros((2, 1, 128));
    let sr_val = Array1::<i64>::from_vec(vec![16000i64]);

    let mut frame_latencies_ms = Vec::new();
    let mut first_trigger_sample: Option<usize> = None;
    let mut max_prob = 0.0f32;
    let mut speech_frames = 0usize;

    let has_sr = inputs.iter().any(|n| n == "sr");

    for (idx, chunk) in stream.chunks_exact(chunk_size).enumerate() {
        let mut input_buf = Vec::with_capacity(context_size + chunk_size);
        input_buf.extend_from_slice(&context);
        input_buf.extend_from_slice(chunk);
        context.copy_from_slice(&chunk[chunk_size - context_size..]);

        let input_arr = Array2::from_shape_vec((1, context_size + chunk_size), input_buf)?;
        let t0 = Instant::now();
        let outputs_map = if has_sr {
            session.run(ort::inputs![
                "input" => Tensor::from_array(input_arr)?,
                "state" => Tensor::from_array(state.clone())?,
                "sr" => Tensor::from_array(sr_val.clone())?,
            ])?
        } else {
            session.run(ort::inputs![
                "input" => Tensor::from_array(input_arr)?,
                "state" => Tensor::from_array(state.clone())?,
            ])?
        };
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        frame_latencies_ms.push(dt_ms);

        let (_, prob_slice) = outputs_map["output"].try_extract_tensor::<f32>()?;
        let prob = prob_slice[0];
        let (st_shape, st_slice) = outputs_map["stateN"].try_extract_tensor::<f32>()?;
        state = Array3::from_shape_vec(
            (st_shape[0] as usize, st_shape[1] as usize, st_shape[2] as usize),
            st_slice.to_vec(),
        )?;

        if prob > max_prob {
            max_prob = prob;
        }
        if prob >= 0.5 {
            speech_frames += 1;
            let chunk_end_sample = (idx + 1) * chunk_size;
            if first_trigger_sample.is_none() && chunk_end_sample >= prefix_silence_samples {
                first_trigger_sample = Some(chunk_end_sample);
            }
        }
    }

    frame_latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let mean_frame_ms =
        frame_latencies_ms.iter().sum::<f64>() / frame_latencies_ms.len().max(1) as f64;
    let p95_frame_ms = frame_latencies_ms
        .get((frame_latencies_ms.len() as f64 * 0.95) as usize)
        .copied()
        .unwrap_or(0.0);
    let onset_latency_ms = first_trigger_sample.map(|trig| {
        ((trig as f64 - true_onset_sample as f64) / 16.0) + p95_frame_ms
    });

    // Now measure real-time idle auto-listen monitoring over `idle_secs` of silence (32ms cadence).
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get() as f64)
        .unwrap_or(1.0);
    let silent_frame = Array2::<f32>::zeros((1, context_size + chunk_size));
    state.fill(0.0);

    let cpu_start = process_cpu_secs();
    let wall_start = Instant::now();
    let total_idle_frames = (idle_secs * 1000) / 32;
    for i in 0..total_idle_frames {
        let outputs_map = if has_sr {
            session.run(ort::inputs![
                "input" => Tensor::from_array(silent_frame.clone())?,
                "state" => Tensor::from_array(state.clone())?,
                "sr" => Tensor::from_array(sr_val.clone())?,
            ])?
        } else {
            session.run(ort::inputs![
                "input" => Tensor::from_array(silent_frame.clone())?,
                "state" => Tensor::from_array(state.clone())?,
            ])?
        };
        let (st_shape, st_slice) = outputs_map["stateN"].try_extract_tensor::<f32>()?;
        state = Array3::from_shape_vec(
            (st_shape[0] as usize, st_shape[1] as usize, st_shape[2] as usize),
            st_slice.to_vec(),
        )?;
        let target = Duration::from_millis((i + 1) * 32);
        let elapsed = wall_start.elapsed();
        if target > elapsed {
            std::thread::sleep(target - elapsed);
        }
    }
    let wall_elapsed = wall_start.elapsed().as_secs_f64();
    let cpu_delta = process_cpu_secs() - cpu_start;
    let idle_cpu_total_pct = (cpu_delta / wall_elapsed / logical_cpus) * 100.0;
    let idle_cpu_one_core_pct = (cpu_delta / wall_elapsed) * 100.0;
    let ram_idle = process_working_set_mb();

    let report = serde_json::json!({
        "ep": ep_name,
        "load_ms": load_ms,
        "ram_before_mb": ram_before,
        "ram_loaded_mb": ram_loaded,
        "ram_after_idle_mb": ram_idle,
        "frame_mean_ms": mean_frame_ms,
        "frame_p95_ms": p95_frame_ms,
        "onset_latency_ms": onset_latency_ms,
        "max_speech_prob": max_prob,
        "speech_frames_detected": speech_frames,
        "idle_window_secs": wall_elapsed,
        "idle_cpu_system_pct": idle_cpu_total_pct,
        "idle_cpu_single_core_pct": idle_cpu_one_core_pct,
    });
    println!("RESULT_JSON:{}", serde_json::to_string(&report)?);
    Ok(())
}

fn run_vram_probe(env: &Environment, model_path: &Path, ep_name: &str) -> Result<()> {
    let proc_before = query_process_vram_mb();
    let gpu_before = query_gpu_total_used_vram_mb();
    let ram_before = process_working_set_mb();

    let t0 = Instant::now();
    let session = build_session(env, model_path, ep_name)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let inputs: Vec<String> = session
        .inputs()
        .iter()
        .map(|i| format!("{}:{:?}", i.name(), i.dtype()))
        .collect();
    std::thread::sleep(Duration::from_millis(500));
    let proc_loaded = query_process_vram_mb();
    let gpu_loaded = query_gpu_total_used_vram_mb();
    let ram_loaded = process_working_set_mb();

    drop(session);
    std::thread::sleep(Duration::from_millis(800));
    let proc_after_drop = query_process_vram_mb();
    let gpu_after_drop = query_gpu_total_used_vram_mb();
    let ram_after_drop = process_working_set_mb();

    let report = serde_json::json!({
        "ep": ep_name,
        "model": model_path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        "inputs": inputs,
        "load_ms": load_ms,
        "proc_vram_before_mb": proc_before,
        "proc_vram_loaded_mb": proc_loaded,
        "proc_vram_after_drop_mb": proc_after_drop,
        "gpu_total_before_mb": gpu_before,
        "gpu_total_loaded_mb": gpu_loaded,
        "gpu_total_after_drop_mb": gpu_after_drop,
        "ram_before_mb": ram_before,
        "ram_loaded_mb": ram_loaded,
        "ram_after_drop_mb": ram_after_drop,
    });
    println!("RESULT_JSON:{}", serde_json::to_string(&report)?);
    Ok(())
}

// --- Pure-Rust zero-VRAM extractive filename summarizer ---

fn stopwords() -> HashSet<&'static str> {
    [
        "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
        "both", "but", "by", "can", "could", "did", "do", "does", "doing", "done", "down",
        "during", "each", "few", "for", "from", "further", "get", "going", "got", "had", "has",
        "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "itself", "just", "know", "let", "like",
        "make", "may", "me", "might", "more", "most", "much", "must", "my", "myself", "need",
        "no", "nor", "not", "now", "of", "off", "okay", "ok", "on", "once", "one", "only", "or",
        "other", "our", "ours", "ourselves", "out", "over", "own", "really", "right", "said",
        "same", "say", "see", "she", "should", "so", "some", "still", "such", "sure", "take",
        "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "thing", "think", "this", "those", "through", "to", "too", "two", "uh", "um",
        "under", "until", "up", "us", "use", "very", "want", "was", "way", "we", "well", "were",
        "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would",
        "yeah", "yes", "yet", "you", "your", "yours", "yourself", "remote", "speaker",
    ]
    .into_iter()
    .collect()
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3040..=0x30FF | 0xAC00..=0xD7AF)
}

fn tokenize_for_summary(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut cjk_run = String::new();
    for ch in text.chars() {
        if is_cjk(ch) {
            if !cur.is_empty() {
                tokens.push(cur.to_lowercase());
                cur.clear();
            }
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() || ch == '-' {
            if !cjk_run.is_empty() {
                push_cjk_ngrams(&cjk_run, &mut tokens);
                cjk_run.clear();
            }
            cur.push(ch);
        } else {
            if !cur.is_empty() {
                tokens.push(cur.to_lowercase());
                cur.clear();
            }
            if !cjk_run.is_empty() {
                push_cjk_ngrams(&cjk_run, &mut tokens);
                cjk_run.clear();
            }
        }
    }
    if !cur.is_empty() {
        tokens.push(cur.to_lowercase());
    }
    if !cjk_run.is_empty() {
        push_cjk_ngrams(&cjk_run, &mut tokens);
    }
    tokens
}

fn push_cjk_ngrams(run: &str, out: &mut Vec<String>) {
    let chars: Vec<char> = run.chars().collect();
    if chars.len() <= 2 {
        out.push(run.to_string());
        return;
    }
    for w in chars.windows(2) {
        let s: String = w.iter().collect();
        if !matches!(s.as_str(), "我们" | "你们" | "他们" | "这个" | "那个" | "一个" | "可以" | "已经" | "就是" | "一下" | "然后" | "但是" | "因为" | "所以") {
            out.push(s);
        }
    }
}

fn sanitize_filename_segment(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || ch.is_control() {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    let collapsed: String = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches(|c: char| c == '.' || c == ' ' || c == '-');
    let upper = trimmed.to_ascii_uppercase();
    let reserved = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7",
        "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    if trimmed.is_empty() || reserved.contains(&upper.as_str()) {
        "Transcript".to_string()
    } else {
        trimmed.chars().take(48).collect::<String>().trim().to_string()
    }
}

fn extract_filename_summary(transcript: &str) -> String {
    let stops = stopwords();
    // Strip speaker prefixes like "[10:00] Me:" or "Remote:" before scoring.
    let cleaned_lines: Vec<String> = transcript
        .lines()
        .map(|l| {
            let s = l.trim();
            if let Some(pos) = s.find(": ") {
                if pos < 24 {
                    return s[pos + 2..].to_string();
                }
            }
            s.to_string()
        })
        .collect();
    let cleaned = cleaned_lines.join(" ");
    let tokens = tokenize_for_summary(&cleaned);
    if tokens.is_empty() {
        return "Transcript".to_string();
    }

    let mut unigram_score: HashMap<String, f64> = HashMap::new();
    let mut bigram_score: HashMap<String, f64> = HashMap::new();
    let total = tokens.len().max(1) as f64;

    for (i, tok) in tokens.iter().enumerate() {
        let trimmed = tok.trim_matches('-');
        let is_cjk_tok = trimmed.chars().any(is_cjk);
        if (!is_cjk_tok && trimmed.len() < 3) || stops.contains(trimmed) {
            continue;
        }
        // Slight boost for terms appearing early in the meeting (agenda/topic introduction)
        // plus logarithmic length weight so domain nouns outrank filler verbs.
        let pos_weight = 1.0 + 0.35 * (1.0 - (i as f64 / total));
        let len_weight = if is_cjk_tok {
            1.4
        } else {
            (trimmed.len().min(12) as f64 / 5.0).clamp(0.8, 1.8)
        };
        *unigram_score.entry(trimmed.to_string()).or_insert(0.0) += pos_weight * len_weight;
    }

    for i in 0..tokens.len().saturating_sub(1) {
        let a = tokens[i].trim_matches('-');
        let b = tokens[i + 1].trim_matches('-');
        if a.is_empty() || b.is_empty() || stops.contains(a) || stops.contains(b) {
            continue;
        }
        if a.chars().any(is_cjk) || b.chars().any(is_cjk) {
            continue;
        }
        if a.len() < 3 || b.len() < 3 || a == b {
            continue;
        }
        let phrase = format!("{a} {b}");
        let pos_weight = 1.0 + 0.3 * (1.0 - (i as f64 / total));
        *bigram_score.entry(phrase).or_insert(0.0) += 2.2 * pos_weight;
    }

    let mut candidates: Vec<(String, f64)> = Vec::new();
    for (p, s) in &bigram_score {
        // Keep bigrams that occur at least twice or have strong combined unigram scores.
        let parts: Vec<&str> = p.split(' ').collect();
        let boost = unigram_score.get(parts[0]).copied().unwrap_or(0.0) * 0.25
            + unigram_score.get(parts[1]).copied().unwrap_or(0.0) * 0.25;
        candidates.push((p.clone(), *s + boost));
    }
    for (w, s) in &unigram_score {
        candidates.push((w.clone(), *s));
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut chosen_words: Vec<String> = Vec::new();
    let mut used_tokens: HashSet<String> = HashSet::new();
    for (cand, _) in candidates {
        let parts: Vec<&str> = cand.split(' ').collect();
        if parts.iter().any(|p| used_tokens.contains(*p)) {
            continue;
        }
        if chosen_words.len() + parts.len() > 5 {
            continue;
        }
        for p in &parts {
            used_tokens.insert((*p).to_string());
            chosen_words.push(capitalize_word(p));
        }
        if chosen_words.len() >= 4 {
            break;
        }
    }

    if chosen_words.is_empty() {
        return "Transcript".to_string();
    }
    sanitize_filename_segment(&chosen_words.join(" "))
}

fn capitalize_word(w: &str) -> String {
    if w.chars().any(is_cjk) {
        return w.to_string();
    }
    let mut chars = w.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

fn run_summary_bench(samples_json: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(samples_json)?;
    let samples: Vec<serde_json::Value> = serde_json::from_str(&raw)?;
    let mut results = Vec::new();
    for sample in &samples {
        let id = sample["id"].as_str().unwrap_or("unknown");
        let text = sample["transcript"].as_str().unwrap_or("");
        let t0 = Instant::now();
        let summary = extract_filename_summary(text);
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        results.push(serde_json::json!({
            "id": id,
            "summary": summary,
            "latency_us": us,
        }));
    }
    println!("RESULT_JSON:{}", serde_json::to_string(&results)?);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        bail!(
            "Usage:\n  ort-probe vad <model.onnx> <wav> <cpu|cuda|directml> <idle_secs> [ort_dylib]\n  ort-probe vram <model.onnx> <cpu|cuda|directml> [ort_dylib]\n  ort-probe summarize <samples.json>"
        );
    }
    match args[1].as_str() {
        "vad" => {
            let model = PathBuf::from(&args[2]);
            let wav = PathBuf::from(&args[3]);
            let ep_name = &args[4];
            let idle_secs: u64 = args[5].parse()?;
            let dylib = args.get(6).map(String::as_str);
            let env = init_ort_dynamic(dylib)?;
            run_vad_bench(&env, &model, &wav, ep_name, idle_secs)?;
        }
        "vram" => {
            let model = PathBuf::from(&args[2]);
            let ep_name = &args[3];
            let dylib = args.get(4).map(String::as_str);
            let env = init_ort_dynamic(dylib)?;
            run_vram_probe(&env, &model, ep_name)?;
        }
        "summarize" => {
            let path = PathBuf::from(&args[2]);
            run_summary_bench(&path)?;
        }
        other => bail!("Unknown subcommand: {other}"),
    }
    Ok(())
}
