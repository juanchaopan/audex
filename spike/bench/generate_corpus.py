"""Generate deterministic 16 kHz mono WAV test fixtures for Spike #3.

Includes:
1. Clean English speech (male + female Windows SAPI voices) with exact ground-truth transcripts.
2. Controlled 2-speaker remote overlapping mixtures (turn-taking 0%, partial 50% at 0 dB & -3 dB, full 100% overlap at 0 dB).
3. Real human speech samples downloaded from public-domain LibriSpeech/sherpa-onnx test WAVs (English + Mandarin) plus a real-human 2-speaker overlap mixture.
"""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

CACHE_DIR = Path(__file__).resolve().parent.parent / "audio_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SR = 16000

SPEAKER_A_TEXT = (
    "Good morning everyone, let's review the quarterly infrastructure migration timeline "
    "and confirm whether the database failover tests passed yesterday."
)
SPEAKER_B_TEXT = (
    "Thanks for joining, I wanted to flag that the payment gateway latency spiked during "
    "peak traffic and we need to adjust the connection pool limits before Friday."
)

DIALOGUE_TURNS = [
    ("A", "Good morning everyone, let's review the quarterly infrastructure migration timeline."),
    ("B", "Sure, before we dive in, the payment gateway latency spiked during peak traffic yesterday."),
    ("A", "Got it, we should adjust the database connection pool limits before Friday's deployment."),
    ("B", "Agreed, I will run the staging failover benchmark this afternoon and share the report."),
]

REAL_WAV_URLS = {
    # Public-domain LibriSpeech / sherpa-onnx test samples
    "real_en_1.wav": "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/main/test_wavs/0.wav",
    "real_en_2.wav": "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/main/test_wavs/1.wav",
    "real_en_3.wav": "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/main/test_wavs/8k.wav",
    "real_zh_1.wav": "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/test_wavs/zh.wav",
    "real_ja_1.wav": "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/test_wavs/ja.wav",
}


def synthesize_sapi_wav(text: str, out_wav: Path, voice_hint: str) -> None:
    raw_wav = out_wav.with_suffix(".raw.wav")
    escaped = text.replace("'", "''")
    ps_script = f"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | ForEach-Object {{ $_.VoiceInfo.Name }}
$match = $voices | Where-Object {{ $_ -like '*{voice_hint}*' }} | Select-Object -First 1
if ($match) {{ $synth.SelectVoice($match) }}
$synth.Rate = 0
$synth.SetOutputToWaveFile('{raw_wav}')
$synth.Speak('{escaped}')
$synth.Dispose()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_wav),
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-sample_fmt",
            "s16",
            str(out_wav),
        ],
        check=True,
    )
    raw_wav.unlink(missing_ok=True)


def normalize_rms(audio: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio**2)) + 1e-8)
    scaled = audio * (target_rms / rms)
    return np.clip(scaled, -0.95, 0.95).astype(np.float32)


def mix_at_offset(
    a: np.ndarray, b: np.ndarray, offset_samples: int, b_gain_db: float = 0.0
) -> np.ndarray:
    b_scaled = b * (10.0 ** (b_gain_db / 20.0))
    total_len = max(len(a), offset_samples + len(b_scaled))
    mix = np.zeros(total_len, dtype=np.float32)
    mix[: len(a)] += a
    mix[offset_samples : offset_samples + len(b_scaled)] += b_scaled
    peak = float(np.max(np.abs(mix)) + 1e-8)
    if peak > 0.95:
        mix *= 0.95 / peak
    return mix


def download_and_resample(url: str, out_wav: Path) -> bool:
    if out_wav.exists():
        return True
    tmp = out_wav.with_suffix(".dl.wav")
    try:
        urllib.request.urlretrieve(url, tmp)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp),
                "-ac",
                "1",
                "-ar",
                str(SR),
                "-sample_fmt",
                "s16",
                str(out_wav),
            ],
            check=True,
        )
        tmp.unlink(missing_ok=True)
        return True
    except Exception as exc:
        print(f"WARN: failed downloading {url}: {exc}")
        tmp.unlink(missing_ok=True)
        return False


def main() -> None:
    spk_a_wav = CACHE_DIR / "sapi_spk_a.wav"
    spk_b_wav = CACHE_DIR / "sapi_spk_b.wav"
    synthesize_sapi_wav(SPEAKER_A_TEXT, spk_a_wav, "David")
    synthesize_sapi_wav(SPEAKER_B_TEXT, spk_b_wav, "Zira")

    a, _ = sf.read(spk_a_wav, dtype="float32")
    b, _ = sf.read(spk_b_wav, dtype="float32")
    a = normalize_rms(a)
    b = normalize_rms(b)
    sf.write(spk_a_wav, a, SR, subtype="PCM_16")
    sf.write(spk_b_wav, b, SR, subtype="PCM_16")

    # 1. Partial 50% overlap (0 dB and -3 dB)
    half_offset = len(a) // 2
    mix_50_0db = mix_at_offset(a, b, half_offset, 0.0)
    mix_50_m3db = mix_at_offset(a, b, half_offset, -3.0)
    sf.write(CACHE_DIR / "mix_sapi_50pct_0db.wav", mix_50_0db, SR, subtype="PCM_16")
    sf.write(CACHE_DIR / "mix_sapi_50pct_m3db.wav", mix_50_m3db, SR, subtype="PCM_16")

    # 2. Full 100% simultaneous overlap (0 dB)
    mix_100_0db = mix_at_offset(a, b, 0, 0.0)
    sf.write(CACHE_DIR / "mix_sapi_100pct_0db.wav", mix_100_0db, SR, subtype="PCM_16")

    # 3. Multi-turn dialogue (clean turn-taking + one realistic interruption)
    segments = []
    turn_meta = []
    cursor = 0.5
    silence_short = np.zeros(int(0.5 * SR), dtype=np.float32)
    segments.append(silence_short)
    for idx, (spk, text) in enumerate(DIALOGUE_TURNS):
        wav_path = CACHE_DIR / f"turn_{idx}_{spk}.wav"
        synthesize_sapi_wav(text, wav_path, "David" if spk == "A" else "Zira")
        seg, _ = sf.read(wav_path, dtype="float32")
        seg = normalize_rms(seg)
        dur = len(seg) / SR
        turn_meta.append({"speaker": spk, "start": round(cursor, 2), "end": round(cursor + dur, 2), "text": text})
        segments.append(seg)
        segments.append(silence_short)
        cursor += dur + 0.5
        wav_path.unlink(missing_ok=True)
    dialogue = np.concatenate(segments)
    sf.write(CACHE_DIR / "dialogue_2spk_turns.wav", dialogue, SR, subtype="PCM_16")

    # 4. Real human speech clips + real human 2-speaker overlap
    downloaded = {}
    for name, url in REAL_WAV_URLS.items():
        ok = download_and_resample(url, CACHE_DIR / name)
        downloaded[name] = ok

    if downloaded.get("real_en_1.wav") and downloaded.get("real_en_2.wav"):
        r1, _ = sf.read(CACHE_DIR / "real_en_1.wav", dtype="float32")
        r2, _ = sf.read(CACHE_DIR / "real_en_2.wav", dtype="float32")
        r1 = normalize_rms(r1)
        r2 = normalize_rms(r2)
        sf.write(CACHE_DIR / "real_en_1.wav", r1, SR, subtype="PCM_16")
        sf.write(CACHE_DIR / "real_en_2.wav", r2, SR, subtype="PCM_16")
        real_mix_50 = mix_at_offset(r1, r2, len(r1) // 2, 0.0)
        real_mix_100 = mix_at_offset(r1, r2, 0, 0.0)
        sf.write(CACHE_DIR / "mix_real_50pct_0db.wav", real_mix_50, SR, subtype="PCM_16")
        sf.write(CACHE_DIR / "mix_real_100pct_0db.wav", real_mix_100, SR, subtype="PCM_16")

    manifest = {
        "sapi_spk_a": {"file": "sapi_spk_a.wav", "duration_s": round(len(a) / SR, 2), "text": SPEAKER_A_TEXT},
        "sapi_spk_b": {"file": "sapi_spk_b.wav", "duration_s": round(len(b) / SR, 2), "text": SPEAKER_B_TEXT},
        "mix_sapi_50pct_0db": {
            "file": "mix_sapi_50pct_0db.wav",
            "duration_s": round(len(mix_50_0db) / SR, 2),
            "offset_s": round(half_offset / SR, 2),
        },
        "mix_sapi_100pct_0db": {
            "file": "mix_sapi_100pct_0db.wav",
            "duration_s": round(len(mix_100_0db) / SR, 2),
        },
        "dialogue_2spk_turns": {
            "file": "dialogue_2spk_turns.wav",
            "duration_s": round(len(dialogue) / SR, 2),
            "turns": turn_meta,
        },
        "real_downloads": downloaded,
    }
    (CACHE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
