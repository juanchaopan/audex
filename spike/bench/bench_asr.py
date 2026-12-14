"""ASR ONNX Benchmark Harness for Spike #3.

Runs each (model, execution_provider) pair in an isolated child process so GPU VRAM
and process RAM measurements are clean, uncontaminated, and include idle teardown verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download, snapshot_download

from metrics import (
    CACHE_ROOT,
    compute_wer,
    dir_size_mb,
    process_ram_mb,
    query_gpu_vram_mb,
    wait_and_sample_vram,
)

SPIKE_DIR = Path(__file__).resolve().parent.parent
AUDIO_DIR = SPIKE_DIR / "audio_cache"
RESULTS_DIR = SPIKE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_onnx_asr_model(model_name: str, quantization: str | None, ep: str, manifest: dict) -> dict:
    import onnx_asr
    import onnxruntime as ort

    providers = [ep]
    if ep != "CPUExecutionProvider":
        providers.append("CPUExecutionProvider")

    avail = ort.get_available_providers()
    if ep not in avail:
        return {"status": "unsupported_ep", "available_providers": avail}

    vram_before = query_gpu_vram_mb()
    ram_before = process_ram_mb()

    sess_opts = ort.SessionOptions()
    if ep == "DmlExecutionProvider":
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    t_load = time.perf_counter()
    model = onnx_asr.load_model(
        model_name,
        quantization=quantization,
        providers=providers,
        sess_options=sess_opts,
    )
    load_ms = (time.perf_counter() - t_load) * 1000.0

    # Measure on SAPI clean English speaker A + real English human speech + multilingual if present
    wav_a, sr = sf.read(AUDIO_DIR / "sapi_spk_a.wav", dtype="float32")
    dur_a = len(wav_a) / sr

    # Warmup
    _ = model.recognize(wav_a[: int(1.5 * sr)], sample_rate=sr)

    t0 = time.perf_counter()
    hyp_a = str(model.recognize(wav_a, sample_rate=sr))
    lat_a_ms = (time.perf_counter() - t0) * 1000.0
    wer_a = compute_wer(manifest["sapi_spk_a"]["text"], hyp_a)

    # Also measure a short 2.0 s utterance (typical finalized utterance latency after pause)
    short_clip = wav_a[: int(2.5 * sr)]
    t1 = time.perf_counter()
    _ = model.recognize(short_clip, sample_rate=sr)
    short_lat_ms = (time.perf_counter() - t1) * 1000.0

    # Real human speech samples
    real_en_hyp = ""
    if (AUDIO_DIR / "real_en_1.wav").exists():
        r1, _ = sf.read(AUDIO_DIR / "real_en_1.wav", dtype="float32")
        real_en_hyp = str(model.recognize(r1, sample_rate=sr))

    real_zh_hyp = ""
    if (AUDIO_DIR / "real_zh_1.wav").exists():
        rz, _ = sf.read(AUDIO_DIR / "real_zh_1.wav", dtype="float32")
        try:
            real_zh_hyp = str(model.recognize(rz, sample_rate=sr))
        except Exception as exc:
            real_zh_hyp = f"ERR:{exc}"

    vram_peak = wait_and_sample_vram(0.4)
    ram_peak = process_ram_mb()

    # Check active providers on internal sessions if exposed
    actual_providers = []
    for attr in ("_encoder", "_decoder_joint", "_model", "_preprocessor"):
        sess = getattr(model, attr, None)
        if sess is not None and hasattr(sess, "get_providers"):
            actual_providers.append(f"{attr}:{sess.get_providers()[0]}")

    del model
    gc.collect()
    vram_after = wait_and_sample_vram(0.8)
    ram_after = process_ram_mb()

    return {
        "status": "ok",
        "mode": "chunked",
        "load_ms": round(load_ms, 1),
        "utterance_dur_s": round(dur_a, 2),
        "final_lat_full_ms": round(lat_a_ms, 1),
        "final_lat_2_5s_ms": round(short_lat_ms, 1),
        "rtf": round((lat_a_ms / 1000.0) / dur_a, 4),
        "wer_sapi_a": round(wer_a, 4),
        "hyp_sapi_a": hyp_a,
        "hyp_real_en": real_en_hyp,
        "hyp_real_zh": real_zh_hyp,
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
        "ram_before_mb": round(ram_before, 1),
        "ram_peak_mb": round(ram_peak, 1),
        "ram_after_drop_mb": round(ram_after, 1),
        "actual_providers": actual_providers,
    }


def run_sherpa_streaming_zipformer(repo_id: str, variant: str, ep: str, manifest: dict) -> dict:
    import sherpa_onnx

    provider_map = {
        "CPUExecutionProvider": "cpu",
        "CUDAExecutionProvider": "cuda",
        "DmlExecutionProvider": "directml",
    }
    sp_provider = provider_map[ep]

    local_dir = CACHE_ROOT / repo_id.replace("/", "__")
    if variant == "en":
        files = [
            "tokens.txt",
            "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
            "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
            "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        ]
    elif variant == "zh-en":
        files = [
            "tokens.txt",
            "encoder-epoch-99-avg-1.int8.onnx",
            "decoder-epoch-99-avg-1.int8.onnx",
            "joiner-epoch-99-avg-1.int8.onnx",
        ]
    elif variant == "nemotron":
        files = [
            "tokens.txt",
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
        ]
    else:
        raise ValueError(variant)

    paths = []
    for fname in files:
        p = Path(hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(local_dir)))
        paths.append(p)
    disk_mb = dir_size_mb(paths)

    vram_before = query_gpu_vram_mb()
    ram_before = process_ram_mb()

    t_load = time.perf_counter()
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(paths[0]),
        encoder=str(paths[1]),
        decoder=str(paths[2]),
        joiner=str(paths[3]),
        num_threads=4,
        sample_rate=16000,
        feature_dim=80,
        provider=sp_provider,
        decoding_method="greedy_search",
    )
    load_ms = (time.perf_counter() - t_load) * 1000.0

    wav_a, sr = sf.read(AUDIO_DIR / "sapi_spk_a.wav", dtype="float32")
    dur_a = len(wav_a) / sr

    def stream_decode(samples: np.ndarray, chunk_ms: int = 160) -> tuple[str, list[float], float]:
        stream = recognizer.create_stream()
        chunk_samples = int(sr * chunk_ms / 1000)
        chunk_latencies: list[float] = []
        for start in range(0, len(samples), chunk_samples):
            chunk = samples[start : start + chunk_samples]
            t_c = time.perf_counter()
            stream.accept_waveform(sr, chunk)
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
            _ = recognizer.get_result(stream)
            chunk_latencies.append((time.perf_counter() - t_c) * 1000.0)
        t_tail = time.perf_counter()
        tail_pad = np.zeros(int(0.5 * sr), dtype=np.float32)
        stream.accept_waveform(sr, tail_pad)
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        text = recognizer.get_result(stream).strip()
        tail_ms = (time.perf_counter() - t_tail) * 1000.0
        return text, chunk_latencies, tail_ms

    # Warmup
    _ = stream_decode(wav_a[: int(1.5 * sr)])

    t_total = time.perf_counter()
    hyp_a, chunk_lats, final_tail_ms = stream_decode(wav_a, chunk_ms=160)
    total_ms = (time.perf_counter() - t_total) * 1000.0
    wer_a = compute_wer(manifest["sapi_spk_a"]["text"], hyp_a)

    real_en_hyp = ""
    if (AUDIO_DIR / "real_en_1.wav").exists():
        r1, _ = sf.read(AUDIO_DIR / "real_en_1.wav", dtype="float32")
        real_en_hyp, _, _ = stream_decode(r1, chunk_ms=160)

    real_zh_hyp = ""
    if (AUDIO_DIR / "real_zh_1.wav").exists():
        rz, _ = sf.read(AUDIO_DIR / "real_zh_1.wav", dtype="float32")
        real_zh_hyp, _, _ = stream_decode(rz, chunk_ms=160)

    vram_peak = wait_and_sample_vram(0.4)
    ram_peak = process_ram_mb()

    del recognizer
    gc.collect()
    vram_after = wait_and_sample_vram(0.8)
    ram_after = process_ram_mb()

    chunk_lats.sort()
    mean_chunk_ms = sum(chunk_lats) / max(len(chunk_lats), 1)
    p95_chunk_ms = chunk_lats[int(len(chunk_lats) * 0.95)] if chunk_lats else 0.0

    return {
        "status": "ok",
        "mode": "streaming",
        "disk_mb": disk_mb,
        "load_ms": round(load_ms, 1),
        "utterance_dur_s": round(dur_a, 2),
        "partial_chunk_cadence_ms": 160,
        "partial_compute_mean_ms": round(mean_chunk_ms, 2),
        "partial_compute_p95_ms": round(p95_chunk_ms, 2),
        "partial_e2e_est_ms": round(160.0 + p95_chunk_ms, 1),
        "final_tail_ms": round(final_tail_ms, 1),
        "total_compute_ms": round(total_ms, 1),
        "rtf": round((total_ms / 1000.0) / dur_a, 4),
        "wer_sapi_a": round(wer_a, 4),
        "hyp_sapi_a": hyp_a,
        "hyp_real_en": real_en_hyp,
        "hyp_real_zh": real_zh_hyp,
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
        "ram_before_mb": round(ram_before, 1),
        "ram_peak_mb": round(ram_peak, 1),
        "ram_after_drop_mb": round(ram_after, 1),
    }


def run_sherpa_sense_voice(ep: str, manifest: dict) -> dict:
    import sherpa_onnx

    repo_id = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    local_dir = CACHE_ROOT / repo_id.replace("/", "__")
    tokens = Path(hf_hub_download(repo_id=repo_id, filename="tokens.txt", local_dir=str(local_dir)))
    model_file = Path(hf_hub_download(repo_id=repo_id, filename="model.int8.onnx", local_dir=str(local_dir)))
    disk_mb = dir_size_mb([tokens, model_file])

    provider_map = {
        "CPUExecutionProvider": "cpu",
        "CUDAExecutionProvider": "cuda",
        "DmlExecutionProvider": "directml",
    }

    vram_before = query_gpu_vram_mb()
    ram_before = process_ram_mb()

    t_load = time.perf_counter()
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model_file),
        tokens=str(tokens),
        num_threads=4,
        use_itn=True,
        provider=provider_map[ep],
    )
    load_ms = (time.perf_counter() - t_load) * 1000.0

    wav_a, sr = sf.read(AUDIO_DIR / "sapi_spk_a.wav", dtype="float32")
    dur_a = len(wav_a) / sr

    def decode(samples: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        s = recognizer.create_stream()
        s.accept_waveform(sr, samples)
        recognizer.decode_stream(s)
        txt = s.result.text.strip()
        return txt, (time.perf_counter() - t0) * 1000.0

    _ = decode(wav_a[: int(1.5 * sr)])
    hyp_a, lat_a_ms = decode(wav_a)
    _, short_lat_ms = decode(wav_a[: int(2.5 * sr)])
    wer_a = compute_wer(manifest["sapi_spk_a"]["text"], hyp_a)

    real_en_hyp = ""
    if (AUDIO_DIR / "real_en_1.wav").exists():
        r1, _ = sf.read(AUDIO_DIR / "real_en_1.wav", dtype="float32")
        real_en_hyp, _ = decode(r1)

    real_zh_hyp = ""
    if (AUDIO_DIR / "real_zh_1.wav").exists():
        rz, _ = sf.read(AUDIO_DIR / "real_zh_1.wav", dtype="float32")
        real_zh_hyp, _ = decode(rz)

    real_ja_hyp = ""
    if (AUDIO_DIR / "real_ja_1.wav").exists():
        rj, _ = sf.read(AUDIO_DIR / "real_ja_1.wav", dtype="float32")
        real_ja_hyp, _ = decode(rj)

    vram_peak = wait_and_sample_vram(0.4)
    ram_peak = process_ram_mb()

    del recognizer
    gc.collect()
    vram_after = wait_and_sample_vram(0.8)
    ram_after = process_ram_mb()

    return {
        "status": "ok",
        "mode": "chunked",
        "disk_mb": disk_mb,
        "load_ms": round(load_ms, 1),
        "utterance_dur_s": round(dur_a, 2),
        "final_lat_full_ms": round(lat_a_ms, 1),
        "final_lat_2_5s_ms": round(short_lat_ms, 1),
        "rtf": round((lat_a_ms / 1000.0) / dur_a, 4),
        "wer_sapi_a": round(wer_a, 4),
        "hyp_sapi_a": hyp_a,
        "hyp_real_en": real_en_hyp,
        "hyp_real_zh": real_zh_hyp,
        "hyp_real_ja": real_ja_hyp,
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
        "ram_before_mb": round(ram_before, 1),
        "ram_peak_mb": round(ram_peak, 1),
        "ram_after_drop_mb": round(ram_after, 1),
    }


def run_ort_encoder_probe(repo_id: str, onnx_files: list[str], ep: str) -> dict:
    """Direct onnxruntime EP verification + VRAM load/release measurement for any ONNX model."""
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if ep not in avail:
        return {"status": "unsupported_ep", "available_providers": avail}

    local_dir = CACHE_ROOT / repo_id.replace("/", "__")
    paths = [Path(hf_hub_download(repo_id=repo_id, filename=f, local_dir=str(local_dir))) for f in onnx_files]
    disk_mb = dir_size_mb(paths)

    vram_before = query_gpu_vram_mb()
    ram_before = process_ram_mb()

    sess_opts = ort.SessionOptions()
    if ep == "DmlExecutionProvider":
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    t_load = time.perf_counter()
    sessions = [ort.InferenceSession(str(p), sess_options=sess_opts, providers=[ep]) for p in paths]
    load_ms = (time.perf_counter() - t_load) * 1000.0
    vram_peak = wait_and_sample_vram(0.4)
    ram_peak = process_ram_mb()
    active_eps = [s.get_providers()[0] for s in sessions]

    del sessions
    gc.collect()
    vram_after = wait_and_sample_vram(0.8)
    ram_after = process_ram_mb()

    return {
        "status": "ok",
        "disk_mb": disk_mb,
        "load_ms": round(load_ms, 1),
        "active_eps": active_eps,
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
        "ram_before_mb": round(ram_before, 1),
        "ram_peak_mb": round(ram_peak, 1),
        "ram_after_drop_mb": round(ram_after, 1),
    }


def run_moonshine_onnx(repo_id: str, ep: str, manifest: dict) -> dict:
    """Run Moonshine Tiny/Base ONNX int8 directly via onnxruntime (greedy decode)."""
    import onnxruntime as ort
    from tokenizers import Tokenizer

    avail = ort.get_available_providers()
    if ep not in avail:
        return {"status": "unsupported_ep", "available_providers": avail}

    local_dir = CACHE_ROOT / repo_id.replace("/", "__")
    enc_path = Path(hf_hub_download(repo_id=repo_id, filename="onnx/encoder_model_int8.onnx", local_dir=str(local_dir)))
    dec_path = Path(hf_hub_download(repo_id=repo_id, filename="onnx/decoder_model_merged_int8.onnx", local_dir=str(local_dir)))
    tok_path = Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json", local_dir=str(local_dir)))
    cfg_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json", local_dir=str(local_dir)))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    disk_mb = dir_size_mb([enc_path, dec_path, tok_path])

    vram_before = query_gpu_vram_mb()
    ram_before = process_ram_mb()

    sess_opts = ort.SessionOptions()
    if ep == "DmlExecutionProvider":
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    t_load = time.perf_counter()
    enc = ort.InferenceSession(str(enc_path), sess_options=sess_opts, providers=[ep])
    dec = ort.InferenceSession(str(dec_path), sess_options=sess_opts, providers=[ep])
    tokenizer = Tokenizer.from_file(str(tok_path))
    load_ms = (time.perf_counter() - t_load) * 1000.0

    num_layers = cfg["decoder_num_hidden_layers"]
    num_heads = cfg["decoder_num_key_value_heads"]
    head_dim = cfg["hidden_size"] // cfg["decoder_num_attention_heads"]
    bos = cfg.get("decoder_start_token_id", 1)
    eos = cfg.get("eos_token_id", 2)

    def decode_wav(audio: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        enc_out = enc.run(None, {"input_values": audio[np.newaxis, :].astype(np.float32)})[0]
        tokens = [bos]
        past = {}
        for i in range(num_layers):
            past[f"past_key_values.{i}.decoder.key"] = np.zeros((1, num_heads, 0, head_dim), dtype=np.float32)
            past[f"past_key_values.{i}.decoder.value"] = np.zeros((1, num_heads, 0, head_dim), dtype=np.float32)
            past[f"past_key_values.{i}.encoder.key"] = np.zeros((1, num_heads, 0, head_dim), dtype=np.float32)
            past[f"past_key_values.{i}.encoder.value"] = np.zeros((1, num_heads, 0, head_dim), dtype=np.float32)
        dec_out_names = [o.name for o in dec.get_outputs()]
        max_tokens = min(192, int(len(audio) / 16000 * 6) + 16)
        for step in range(max_tokens):
            inputs = {
                "input_ids": np.array([[tokens[-1]]], dtype=np.int64),
                "encoder_hidden_states": enc_out,
                "use_cache_branch": np.array([step > 0], dtype=bool),
                **past,
            }
            outs = dec.run(None, inputs)
            logits = outs[0][0, -1]
            next_tok = int(np.argmax(logits))
            if next_tok == eos:
                break
            tokens.append(next_tok)
            for name, val in zip(dec_out_names[1:], outs[1:]):
                past_name = name.replace("present.", "past_key_values.")
                if step == 0 or ".decoder." in past_name:
                    past[past_name] = val
        text = tokenizer.decode(tokens[1:], skip_special_tokens=True).strip()
        return text, (time.perf_counter() - t0) * 1000.0

    wav_a, sr = sf.read(AUDIO_DIR / "sapi_spk_a.wav", dtype="float32")
    dur_a = len(wav_a) / sr

    _ = decode_wav(wav_a[: int(1.5 * sr)])
    hyp_a, lat_a_ms = decode_wav(wav_a)
    _, short_lat_ms = decode_wav(wav_a[: int(2.5 * sr)])
    wer_a = compute_wer(manifest["sapi_spk_a"]["text"], hyp_a)

    real_en_hyp = ""
    if (AUDIO_DIR / "real_en_1.wav").exists():
        r1, _ = sf.read(AUDIO_DIR / "real_en_1.wav", dtype="float32")
        real_en_hyp, _ = decode_wav(r1)

    vram_peak = wait_and_sample_vram(0.4)
    ram_peak = process_ram_mb()
    active_eps = [enc.get_providers()[0], dec.get_providers()[0]]

    del enc, dec
    gc.collect()
    vram_after = wait_and_sample_vram(0.8)
    ram_after = process_ram_mb()

    return {
        "status": "ok",
        "mode": "chunked",
        "disk_mb": disk_mb,
        "load_ms": round(load_ms, 1),
        "utterance_dur_s": round(dur_a, 2),
        "final_lat_full_ms": round(lat_a_ms, 1),
        "final_lat_2_5s_ms": round(short_lat_ms, 1),
        "rtf": round((lat_a_ms / 1000.0) / dur_a, 4),
        "wer_sapi_a": round(wer_a, 4),
        "hyp_sapi_a": hyp_a,
        "hyp_real_en": real_en_hyp,
        "active_eps": active_eps,
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
        "ram_before_mb": round(ram_before, 1),
        "ram_peak_mb": round(ram_peak, 1),
        "ram_after_drop_mb": round(ram_after, 1),
    }


BENCH_CATALOG = [
    # (id, kind, spec, eps_to_test)
    ("zipformer-en-int8", "sherpa_stream", ("csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26", "en"), ["CPUExecutionProvider", "CUDAExecutionProvider"]),
    ("zipformer-en-int8-ort-dml", "ort_probe", ("csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26", ["encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx", "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx", "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx"]), ["DmlExecutionProvider"]),
    ("zipformer-zh-en-int8", "sherpa_stream", ("csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20", "zh-en"), ["CPUExecutionProvider", "CUDAExecutionProvider"]),
    ("sense-voice-int8", "sherpa_sense", None, ["CPUExecutionProvider", "CUDAExecutionProvider"]),
    ("sense-voice-int8-ort-dml", "ort_probe", ("csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17", ["model.int8.onnx"]), ["DmlExecutionProvider"]),
    ("moonshine-tiny-int8", "moonshine", "onnx-community/moonshine-tiny-ONNX", ["CPUExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider"]),
    ("moonshine-base-int8", "moonshine", "onnx-community/moonshine-base-ONNX", ["CPUExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider"]),
    ("parakeet-tdt-0.6b-v2-int8", "onnx_asr", ("nemo-parakeet-tdt-0.6b-v2", "int8"), ["CPUExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider"]),
    ("parakeet-tdt-0.6b-v3-int8", "onnx_asr", ("nemo-parakeet-tdt-0.6b-v3", "int8"), ["CPUExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider"]),
    ("nemotron-3.5-streaming-int8", "sherpa_stream", ("csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11", "nemotron"), ["CPUExecutionProvider", "CUDAExecutionProvider"]),
    ("nemotron-3.5-streaming-int8-ort-dml", "ort_probe", ("csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11", ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"]), ["DmlExecutionProvider"]),
    ("whisper-small-int8", "onnx_asr", ("onnx-community/whisper-small", "int8"), ["CPUExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider"]),
    ("whisper-large-v3-turbo-int8", "onnx_asr", ("onnx-community/whisper-large-v3-turbo", "int8"), ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]),
]


def run_worker(model_id: str, ep: str) -> None:
    manifest = json.loads((AUDIO_DIR / "manifest.json").read_text(encoding="utf-8"))
    entry = next(e for e in BENCH_CATALOG if e[0] == model_id)
    _, kind, spec, _ = entry
    try:
        if kind == "onnx_asr":
            res = run_onnx_asr_model(spec[0], spec[1], ep, manifest)
        elif kind == "sherpa_stream":
            res = run_sherpa_streaming_zipformer(spec[0], spec[1], ep, manifest)
        elif kind == "sherpa_sense":
            res = run_sherpa_sense_voice(ep, manifest)
        elif kind == "moonshine":
            res = run_moonshine_onnx(spec, ep, manifest)
        elif kind == "ort_probe":
            res = run_ort_encoder_probe(spec[0], spec[1], ep)
        else:
            res = {"status": "unknown_kind"}
    except Exception as exc:
        res = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    res["model_id"] = model_id
    res["ep"] = ep
    print("RESULT_JSON:" + json.dumps(res, ensure_ascii=False))


def run_orchestrator(only: list[str] | None = None) -> None:
    gpu_py = SPIKE_DIR / ".venv-gpu" / "Scripts" / "python.exe"
    dml_py = SPIKE_DIR / ".venv-dml" / "Scripts" / "python.exe"
    all_results = []
    for model_id, _, _, eps in BENCH_CATALOG:
        if only and model_id not in only:
            continue
        for ep in eps:
            py = dml_py if ep == "DmlExecutionProvider" else gpu_py
            print(f">>> Benchmarking {model_id} on {ep} ...", flush=True)
            proc = subprocess.run(
                [str(py), str(Path(__file__).resolve()), "--worker", model_id, ep],
                capture_output=True,
                text=True,
                timeout=600,
            )
            result = None
            for line in proc.stdout.splitlines():
                if line.startswith("RESULT_JSON:"):
                    result = json.loads(line[len("RESULT_JSON:") :])
            if result is None:
                result = {
                    "model_id": model_id,
                    "ep": ep,
                    "status": "crash",
                    "returncode": proc.returncode,
                    "stderr_tail": proc.stderr[-800:],
                }
            all_results.append(result)
            print(f"    -> {result.get('status')} | lat={result.get('final_lat_full_ms') or result.get('partial_e2e_est_ms')}ms | wer={result.get('wer_sapi_a')} | vram_peak={result.get('vram_peak')}", flush=True)

    out_path = RESULTS_DIR / "asr_results.json"
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(all_results)} ASR benchmark records to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("MODEL_ID", "EP"))
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker[0], args.worker[1])
    else:
        run_orchestrator(args.only)


if __name__ == "__main__":
    main()
