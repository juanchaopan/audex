"""Shared resource and accuracy measurement utilities for Spike #3."""

from __future__ import annotations

import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
import re
import subprocess
import time
from pathlib import Path
from typing import Iterable

import psutil

CACHE_ROOT = Path(__file__).resolve().parent.parent / ".cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return [w for w in text.split() if w]


def compute_wer(ref: str, hyp: str) -> float:
    r = normalize_text(ref)
    h = normalize_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / len(r)


def content_word_recall(ref: str, hyp: str) -> float:
    stops = {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "i",
        "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "we", "with",
    }
    r_words = [w for w in normalize_text(ref) if w not in stops and len(w) >= 3]
    h_set = set(normalize_text(hyp))
    if not r_words:
        return 1.0
    hits = sum(1 for w in r_words if w in h_set)
    return hits / len(r_words)


def query_gpu_vram_mb(pid: int | None = None) -> dict[str, float | None]:
    """Query both per-process CUDA compute VRAM and total GPU used VRAM via nvidia-smi."""
    if pid is None:
        pid = os.getpid()
    proc_mb: float | None = None
    total_mb: float | None = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        first = out.strip().splitlines()[0].strip()
        total_mb = float(first)
    except Exception:
        total_mb = None

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        acc = 0.0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0] == str(pid):
                acc += float(parts[1])
        proc_mb = acc
    except Exception:
        proc_mb = None

    return {"proc_vram_mb": proc_mb, "gpu_total_vram_mb": total_mb}


def process_ram_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def dir_size_mb(paths: Iterable[Path]) -> float:
    total = 0
    seen: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp in seen or not rp.exists():
            continue
        seen.add(rp)
        if rp.is_file():
            total += rp.stat().st_size
        elif rp.is_dir():
            for f in rp.rglob("*"):
                if f.is_file():
                    total += f.stat().st_size
    return round(total / (1024.0 * 1024.0), 1)


def wait_and_sample_vram(delay_s: float = 0.4) -> dict[str, float | None]:
    time.sleep(delay_s)
    return query_gpu_vram_mb()
