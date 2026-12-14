"""Low-VRAM Local Filename Summarization Benchmark for Spike #3.

Compares:
1. Pure-Rust zero-VRAM extractive/keyphrase summarizer (via ort-probe.exe)
2. ONNX Flan-T5-Small int8 (onnx-community/flan-t5-small-ONNX) on CPU and CUDA
3. ONNX SmolLM2-135M-Instruct int8 (onnx-community/SmolLM2-135M-Instruct-ONNX) on CPU and CUDA
"""

from __future__ import annotations

import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from metrics import (
    CACHE_ROOT,
    dir_size_mb,
    process_ram_mb,
    query_gpu_vram_mb,
    wait_and_sample_vram,
)

SPIKE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_PATH = Path(__file__).resolve().parent / "summary_samples.json"
RESULTS_DIR = SPIKE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_rust_extractive() -> dict:
    exe = SPIKE_DIR / "ort-probe" / "target" / "release" / "ort-probe.exe"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(exe), "summarize", str(SAMPLES_PATH)],
        capture_output=True,
        text=True,
        check=True,
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    items = []
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            items = json.loads(line[len("RESULT_JSON:") :])
    return {
        "approach": "pure_rust_extractive",
        "disk_mb": 0.0,
        "vram_mb": 0.0,
        "ram_delta_mb": 0.0,
        "total_wall_ms_including_process_start": round(total_ms, 2),
        "samples": items,
    }


def run_flan_t5_small(ep: str = "CPUExecutionProvider") -> dict:
    repo_id = "onnx-community/flan-t5-small-ONNX"
    local_dir = CACHE_ROOT / repo_id.replace("/", "__")
    enc_path = Path(hf_hub_download(repo_id=repo_id, filename="onnx/encoder_model_int8.onnx", local_dir=str(local_dir)))
    dec_path = Path(hf_hub_download(repo_id=repo_id, filename="onnx/decoder_model_int8.onnx", local_dir=str(local_dir)))
    tok_path = Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json", local_dir=str(local_dir)))
    disk_mb = dir_size_mb([enc_path, dec_path, tok_path])

    vram_before = query_gpu_vram_mb()
    ram_before = process_ram_mb()

    t_load = time.perf_counter()
    enc = ort.InferenceSession(str(enc_path), providers=[ep, "CPUExecutionProvider"])
    dec = ort.InferenceSession(str(dec_path), providers=[ep, "CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(tok_path))
    load_ms = (time.perf_counter() - t_load) * 1000.0

    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    outputs = []
    for s in samples:
        prompt = f"Write a short 3 to 5 word meeting title for this transcript:\n{s['transcript']}"
        enc_ids = tok.encode(prompt).ids[:512]
        input_ids = np.array([enc_ids], dtype=np.int64)
        attn_mask = np.ones_like(input_ids, dtype=np.int64)

        t0 = time.perf_counter()
        hidden = enc.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
        dec_ids = [0]  # T5 pad/start token
        for _ in range(14):
            logits = dec.run(
                None,
                {
                    "input_ids": np.array([dec_ids], dtype=np.int64),
                    "encoder_hidden_states": hidden,
                    "encoder_attention_mask": attn_mask,
                },
            )[0]
            nxt = int(np.argmax(logits[0, -1]))
            if nxt == 1:  # EOS
                break
            dec_ids.append(nxt)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        title = tok.decode(dec_ids[1:], skip_special_tokens=True).strip()
        outputs.append({"id": s["id"], "summary": title, "latency_ms": round(lat_ms, 1)})

    vram_peak = wait_and_sample_vram(0.3)
    ram_peak = process_ram_mb()
    active_eps = [enc.get_providers()[0], dec.get_providers()[0]]

    del enc, dec
    gc.collect()
    vram_after = wait_and_sample_vram(0.5)
    return {
        "approach": f"flan-t5-small-int8 ({ep})",
        "repo": repo_id,
        "disk_mb": disk_mb,
        "load_ms": round(load_ms, 1),
        "active_eps": active_eps,
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
        "ram_before_mb": round(ram_before, 1),
        "ram_peak_mb": round(ram_peak, 1),
        "samples": outputs,
    }


def run_smollm2_135m(ep: str = "CPUExecutionProvider") -> dict:
    repo_id = "onnx-community/SmolLM2-135M-Instruct-ONNX"
    local_dir = CACHE_ROOT / repo_id.replace("/", "__")
    model_path = Path(hf_hub_download(repo_id=repo_id, filename="onnx/model_int8.onnx", local_dir=str(local_dir)))
    tok_path = Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json", local_dir=str(local_dir)))
    cfg_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json", local_dir=str(local_dir)))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    disk_mb = dir_size_mb([model_path, tok_path])

    vram_before = query_gpu_vram_mb()
    ram_before = process_ram_mb()

    t_load = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), providers=[ep, "CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(tok_path))
    load_ms = (time.perf_counter() - t_load) * 1000.0

    num_layers = cfg["num_hidden_layers"]
    num_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    eos_id = cfg.get("eos_token_id", 2)
    out_names = [o.name for o in sess.get_outputs()]
    in_names = {i.name for i in sess.get_inputs()}

    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    outputs = []
    for s in samples:
        prompt = (
            "<|im_start|>system\nReply with ONLY a 3 to 5 word filename title for the meeting transcript. No quotes or punctuation.<|im_end|>\n"
            f"<|im_start|>user\n{s['transcript']}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        ids = tok.encode(prompt).ids
        t0 = time.perf_counter()
        past = {}
        for i in range(num_layers):
            past[f"past_key_values.{i}.key"] = np.zeros((1, num_kv_heads, 0, head_dim), dtype=np.float32)
            past[f"past_key_values.{i}.value"] = np.zeros((1, num_kv_heads, 0, head_dim), dtype=np.float32)

        cur_ids = np.array([ids], dtype=np.int64)
        total_len = len(ids)
        gen_ids = []
        for _ in range(12):
            attn = np.ones((1, total_len), dtype=np.int64)
            feed = {"input_ids": cur_ids, "attention_mask": attn, **past}
            if "position_ids" in in_names:
                seq = cur_ids.shape[1]
                feed["position_ids"] = np.arange(total_len - seq, total_len, dtype=np.int64)[np.newaxis, :]
            outs = sess.run(None, feed)
            nxt = int(np.argmax(outs[0][0, -1]))
            if nxt == eos_id:
                break
            gen_ids.append(nxt)
            for name, val in zip(out_names[1:], outs[1:]):
                past[name.replace("present.", "past_key_values.")] = val
            cur_ids = np.array([[nxt]], dtype=np.int64)
            total_len += 1
        lat_ms = (time.perf_counter() - t0) * 1000.0
        title = tok.decode(gen_ids, skip_special_tokens=True).strip().splitlines()[0] if gen_ids else ""
        outputs.append({"id": s["id"], "summary": title, "latency_ms": round(lat_ms, 1)})

    vram_peak = wait_and_sample_vram(0.3)
    ram_peak = process_ram_mb()
    active_ep = sess.get_providers()[0]

    del sess
    gc.collect()
    vram_after = wait_and_sample_vram(0.5)
    return {
        "approach": f"SmolLM2-135M-Instruct-int8 ({ep})",
        "repo": repo_id,
        "disk_mb": disk_mb,
        "load_ms": round(load_ms, 1),
        "active_ep": active_ep,
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
        "ram_before_mb": round(ram_before, 1),
        "ram_peak_mb": round(ram_peak, 1),
        "samples": outputs,
    }


def main() -> None:
    report = {
        "pure_rust_extractive": run_rust_extractive(),
        "flan_t5_small_cpu": run_flan_t5_small("CPUExecutionProvider"),
        "flan_t5_small_cuda": run_flan_t5_small("CUDAExecutionProvider"),
        "smollm2_135m_cpu": run_smollm2_135m("CPUExecutionProvider"),
        "smollm2_135m_cuda": run_smollm2_135m("CUDAExecutionProvider"),
    }
    out_path = RESULTS_DIR / "summary_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved summary benchmark results to {out_path}")


if __name__ == "__main__":
    main()
