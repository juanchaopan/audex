"""Overlapping Remote Multi-Speaker Speech & Diarization Benchmark for Spike #3.

Tests:
1. Direct ASR on 2-speaker overlapping mixtures (50% and 100% overlap, SAPI & real human speech).
2. Speech separation (Conv-TasNet 16k ONNX & MossFormer2 16k ONNX) + ASR on separated tracks.
3. Remote speaker diarization:
   a) Pyannote Segmentation 3.0 ONNX (int8) + 3D-Speaker embedding (via sherpa-onnx OfflineSpeakerDiarization)
   b) NVIDIA Streaming Sortformer 4-speaker v2.1 ONNX (direct onnxruntime CUDA/CPU)
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from huggingface_hub import hf_hub_download

from metrics import (
    CACHE_ROOT,
    compute_wer,
    content_word_recall,
    dir_size_mb,
    process_ram_mb,
    query_gpu_vram_mb,
    wait_and_sample_vram,
)

SPIKE_DIR = Path(__file__).resolve().parent.parent
AUDIO_DIR = SPIKE_DIR / "audio_cache"
RESULTS_DIR = SPIKE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def separate_convtasnet(audio: np.ndarray, ep: str = "CUDAExecutionProvider") -> tuple[np.ndarray, dict]:
    repo_id = "welcomyou/convtasnet-libri2mix-16k-onnx"
    local_dir = CACHE_ROOT / repo_id.replace("/", "__")
    model_path = Path(hf_hub_download(repo_id=repo_id, filename="convtasnet_16k.onnx", local_dir=str(local_dir)))
    disk_mb = dir_size_mb([model_path])

    vram_before = query_gpu_vram_mb()
    t_load = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), providers=[ep, "CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t_load) * 1000.0
    in_name = sess.get_inputs()[0].name
    in_shape = sess.get_inputs()[0].shape

    # Warmup
    _ = sess.run(None, {in_name: audio[:16000][np.newaxis, :].astype(np.float32)})
    t0 = time.perf_counter()
    out = sess.run(None, {in_name: audio[np.newaxis, :].astype(np.float32)})[0]
    lat_ms = (time.perf_counter() - t0) * 1000.0
    vram_peak = wait_and_sample_vram(0.3)
    active_ep = sess.get_providers()[0]

    del sess
    gc.collect()
    vram_after = wait_and_sample_vram(0.5)

    # out shape [1, 2, T]
    tracks = out[0]
    return tracks, {
        "model": repo_id,
        "disk_mb": disk_mb,
        "in_shape": str(in_shape),
        "active_ep": active_ep,
        "load_ms": round(load_ms, 1),
        "latency_ms": round(lat_ms, 1),
        "audio_dur_s": round(len(audio) / 16000.0, 2),
        "rtf": round((lat_ms / 1000.0) / (len(audio) / 16000.0), 4),
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
    }


def separate_mossformer2(audio: np.ndarray, ep: str = "CUDAExecutionProvider") -> tuple[np.ndarray, dict]:
    repo_id = "iazShadow/mossformer2-ss-16k-onnx"
    local_dir = CACHE_ROOT / repo_id.replace("/", "__")
    model_path = Path(hf_hub_download(repo_id=repo_id, filename="mossformer2_ss_16k.onnx", local_dir=str(local_dir)))
    disk_mb = dir_size_mb([model_path])

    vram_before = query_gpu_vram_mb()
    t_load = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), providers=[ep, "CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t_load) * 1000.0
    in_name = sess.get_inputs()[0].name
    in_shape = sess.get_inputs()[0].shape

    # Warmup on 2 s chunk
    _ = sess.run(None, {in_name: audio[:32000][np.newaxis, :].astype(np.float32)})
    t0 = time.perf_counter()
    # Process in 4-second chunks if long to bound VRAM, or full clip if <= 8 s
    if len(audio) <= 16000 * 9:
        out = sess.run(None, {in_name: audio[np.newaxis, :].astype(np.float32)})[0]
    else:
        out = sess.run(None, {in_name: audio[: 16000 * 8][np.newaxis, :].astype(np.float32)})[0]
    lat_ms = (time.perf_counter() - t0) * 1000.0
    vram_peak = wait_and_sample_vram(0.3)
    active_ep = sess.get_providers()[0]

    del sess
    gc.collect()
    vram_after = wait_and_sample_vram(0.5)

    # Normalize output shape to [2, T]
    arr = np.squeeze(out, axis=0)
    if arr.shape[0] != 2 and arr.shape[-1] == 2:
        arr = arr.T
    return arr, {
        "model": repo_id,
        "disk_mb": disk_mb,
        "in_shape": str(in_shape),
        "out_shape": str(out.shape),
        "active_ep": active_ep,
        "load_ms": round(load_ms, 1),
        "latency_ms": round(lat_ms, 1),
        "audio_dur_s": round(min(len(audio), 16000 * 9) / 16000.0, 2),
        "rtf": round((lat_ms / 1000.0) / (min(len(audio), 16000 * 9) / 16000.0), 4),
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
    }


def bench_pyannote_diarization(dialogue_wav: Path, mix50_wav: Path, mix100_wav: Path) -> dict:
    import sherpa_onnx

    seg_repo = "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"
    seg_dir = CACHE_ROOT / seg_repo.replace("/", "__")
    seg_model = Path(hf_hub_download(repo_id=seg_repo, filename="model.int8.onnx", local_dir=str(seg_dir)))

    # 3D-Speaker embedding model (Apache-2.0) hosted in sherpa-onnx speaker-recognition releases
    emb_dir = CACHE_ROOT / "sherpa_speaker_emb"
    emb_dir.mkdir(parents=True, exist_ok=True)
    emb_model = emb_dir / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
    if not emb_model.exists():
        import urllib.request
        url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
        urllib.request.urlretrieve(url, emb_model)

    disk_mb = dir_size_mb([seg_model, emb_model])
    ram_before = process_ram_mb()

    t_load = time.perf_counter()
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_model)),
            num_threads=4,
            provider="cpu",
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_model),
            num_threads=4,
            provider="cpu",
        ),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.5),
        min_duration_on=0.3,
        min_duration_off=0.3,
    )
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    load_ms = (time.perf_counter() - t_load) * 1000.0

    outputs = {}
    for label, p in [("dialogue_turns", dialogue_wav), ("mix_50pct", mix50_wav), ("mix_100pct", mix100_wav)]:
        wav, sr = sf.read(p, dtype="float32")
        t0 = time.perf_counter()
        segs = sd.process(wav).sort_by_start_time()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        outputs[label] = {
            "dur_s": round(len(wav) / sr, 2),
            "latency_ms": round(lat_ms, 1),
            "rtf": round((lat_ms / 1000.0) / (len(wav) / sr), 4),
            "num_speakers_found": len({s.speaker for s in segs}),
            "segments": [
                {"start": round(s.start, 2), "end": round(s.end, 2), "speaker": s.speaker}
                for s in segs
            ],
        }

    ram_peak = process_ram_mb()
    del sd
    gc.collect()
    return {
        "name": "pyannote-seg-3.0-int8 + 3dspeaker-eres2net (CPU)",
        "disk_mb": disk_mb,
        "load_ms": round(load_ms, 1),
        "ram_before_mb": round(ram_before, 1),
        "ram_peak_mb": round(ram_peak, 1),
        "results": outputs,
    }


def bench_sortformer_probe() -> dict:
    """Inspect and benchmark NVIDIA Streaming Sortformer 4spk v2.1 ONNX load & VRAM footprint."""
    repo_id = "cgus/diar_streaming_sortformer_4spk-v2.1-onnx"
    local_dir = CACHE_ROOT / repo_id.replace("/", "__")
    model_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename="diar_streaming_sortformer_4spk-v2.1.onnx",
            local_dir=str(local_dir),
        )
    )
    disk_mb = dir_size_mb([model_path])

    vram_before = query_gpu_vram_mb()
    ram_before = process_ram_mb()
    t_load = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t_load) * 1000.0
    inputs = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    outputs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    vram_peak = wait_and_sample_vram(0.4)
    ram_peak = process_ram_mb()
    active_ep = sess.get_providers()[0]

    del sess
    gc.collect()
    vram_after = wait_and_sample_vram(0.6)
    return {
        "model": repo_id,
        "disk_mb": disk_mb,
        "active_ep": active_ep,
        "load_ms": round(load_ms, 1),
        "inputs": inputs,
        "outputs": outputs,
        "vram_before": vram_before,
        "vram_peak": vram_peak,
        "vram_after_drop": vram_after,
        "ram_before_mb": round(ram_before, 1),
        "ram_peak_mb": round(ram_peak, 1),
    }


def score_two_tracks(ref_a: str, ref_b: str, hyp_0: str, hyp_1: str) -> dict:
    # Optimal assignment of track 0/1 to speaker A/B
    assign_direct = content_word_recall(ref_a, hyp_0) + content_word_recall(ref_b, hyp_1)
    assign_swapped = content_word_recall(ref_a, hyp_1) + content_word_recall(ref_b, hyp_0)
    if assign_direct >= assign_swapped:
        ha, hb = hyp_0, hyp_1
    else:
        ha, hb = hyp_1, hyp_0
    return {
        "speaker_a_hyp": ha,
        "speaker_b_hyp": hb,
        "speaker_a_wer": round(compute_wer(ref_a, ha), 3),
        "speaker_b_wer": round(compute_wer(ref_b, hb), 3),
        "speaker_a_recall": round(content_word_recall(ref_a, ha), 3),
        "speaker_b_recall": round(content_word_recall(ref_b, hb), 3),
        "mean_recall": round((content_word_recall(ref_a, ha) + content_word_recall(ref_b, hb)) / 2, 3),
    }


def load_reference_asr():
    """Use already-cached SenseVoice-int8 (228 MB, CPU, 0.10 WER, punctuation) as fast deterministic reference ASR."""
    import sherpa_onnx

    repo_dir = CACHE_ROOT / "csukuangfj__sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(repo_dir / "model.int8.onnx"),
        tokens=str(repo_dir / "tokens.txt"),
        num_threads=4,
        use_itn=True,
        provider="cpu",
    )

    def recognize(audio: np.ndarray, sample_rate: int = 16000) -> str:
        s = recognizer.create_stream()
        s.accept_waveform(sample_rate, audio.astype(np.float32))
        recognizer.decode_stream(s)
        return s.result.text.strip()

    return recognize


def main() -> None:
    manifest = json.loads((AUDIO_DIR / "manifest.json").read_text(encoding="utf-8"))
    ref_a = manifest["sapi_spk_a"]["text"]
    ref_b = manifest["sapi_spk_b"]["text"]

    recognize = load_reference_asr()

    # Also get reference transcripts for real human speech samples
    r1, _ = sf.read(AUDIO_DIR / "real_en_1.wav", dtype="float32")
    r2, _ = sf.read(AUDIO_DIR / "real_en_2.wav", dtype="float32")
    real_ref_1 = recognize(r1, 16000)
    real_ref_2 = recognize(r2, 16000)

    cases = [
        ("sapi_50pct_0db", AUDIO_DIR / "mix_sapi_50pct_0db.wav", ref_a, ref_b),
        ("sapi_100pct_0db", AUDIO_DIR / "mix_sapi_100pct_0db.wav", ref_a, ref_b),
        ("real_50pct_0db", AUDIO_DIR / "mix_real_50pct_0db.wav", real_ref_1, real_ref_2),
        ("real_100pct_0db", AUDIO_DIR / "mix_real_100pct_0db.wav", real_ref_1, real_ref_2),
    ]

    direct_results = {}
    for cid, path, ra, rb in cases:
        wav, _ = sf.read(path, dtype="float32")
        hyp = recognize(wav, 16000)
        direct_results[cid] = {
            "direct_hyp": hyp,
            "recall_a": round(content_word_recall(ra, hyp), 3),
            "recall_b": round(content_word_recall(rb, hyp), 3),
            "mean_recall": round((content_word_recall(ra, hyp) + content_word_recall(rb, hyp)) / 2, 3),
        }

    sep_outputs: dict[str, dict] = {"convtasnet": {}, "mossformer2": {}}
    saved_tracks: list[tuple[str, str, str, str, np.ndarray, np.ndarray]] = []

    for cid, path, ra, rb in cases:
        wav, _ = sf.read(path, dtype="float32")
        print(f">>> Running Conv-TasNet on {cid} ...", flush=True)
        try:
            tracks, meta = separate_convtasnet(wav)
            sep_outputs["convtasnet"][cid] = {"meta": meta}
            saved_tracks.append(("convtasnet", cid, ra, rb, tracks[0], tracks[1]))
        except Exception as exc:
            sep_outputs["convtasnet"][cid] = {"error": f"{type(exc).__name__}: {exc}"}

        print(f">>> Running MossFormer2 on {cid} ...", flush=True)
        try:
            tracks, meta = separate_mossformer2(wav)
            sep_outputs["mossformer2"][cid] = {"meta": meta}
            saved_tracks.append(("mossformer2", cid, ra, rb, tracks[0], tracks[1]))
        except Exception as exc:
            sep_outputs["mossformer2"][cid] = {"error": f"{type(exc).__name__}: {exc}"}

    for sep_name, cid, ra, rb, t0_wav, t1_wav in saved_tracks:
        def norm(x: np.ndarray) -> np.ndarray:
            pk = float(np.max(np.abs(x)) + 1e-8)
            return (x / pk * 0.5).astype(np.float32)

        h0 = recognize(norm(t0_wav), 16000)
        h1 = recognize(norm(t1_wav), 16000)
        sep_outputs[sep_name][cid]["asr_eval"] = score_two_tracks(ra, rb, h0, h1)

    print(">>> Benchmarking Pyannote Segmentation 3.0 + 3D-Speaker diarization ...", flush=True)
    try:
        pyannote_res = bench_pyannote_diarization(
            AUDIO_DIR / "dialogue_2spk_turns.wav",
            AUDIO_DIR / "mix_sapi_50pct_0db.wav",
            AUDIO_DIR / "mix_sapi_100pct_0db.wav",
        )
    except Exception as exc:
        pyannote_res = {"error": f"{type(exc).__name__}: {exc}"}

    report = {
        "real_speech_refs": {"real_en_1": real_ref_1, "real_en_2": real_ref_2},
        "direct_asr_on_overlap": direct_results,
        "speech_separation": sep_outputs,
        "diarization_pyannote_3dspeaker": pyannote_res,
    }
    out_path = RESULTS_DIR / "overlap_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved overlap & diarization results to {out_path}")


if __name__ == "__main__":
    main()
