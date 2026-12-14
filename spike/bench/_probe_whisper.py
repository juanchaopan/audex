import gc, json, sys, time
import onnx_asr, onnxruntime as ort, soundfile as sf
sys.path.insert(0, "spike/bench")
from metrics import compute_wer, process_ram_mb, query_gpu_vram_mb, wait_and_sample_vram

model_name, quant, ep = sys.argv[1], sys.argv[2], sys.argv[3]
q = None if quant == "none" else quant
manifest = json.loads(open("spike/audio_cache/manifest.json", encoding="utf-8").read())

so = ort.SessionOptions()
if ep == "DmlExecutionProvider":
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

vb = query_gpu_vram_mb()
rb = process_ram_mb()
t_load = time.perf_counter()
model = onnx_asr.load_model(model_name, quantization=q, providers=[ep, "CPUExecutionProvider"], sess_options=so)
load_ms = (time.perf_counter() - t_load) * 1000.0

wav_a, sr = sf.read("spike/audio_cache/sapi_spk_a.wav", dtype="float32")
_ = model.recognize(wav_a[:int(1.5*sr)], sample_rate=sr)
t0 = time.perf_counter()
hyp_a = str(model.recognize(wav_a, sample_rate=sr))
lat_full = (time.perf_counter() - t0) * 1000.0
t1 = time.perf_counter()
_ = model.recognize(wav_a[:int(2.5*sr)], sample_rate=sr)
lat_25 = (time.perf_counter() - t1) * 1000.0

r1, _ = sf.read("spike/audio_cache/real_en_1.wav", dtype="float32")
rz, _ = sf.read("spike/audio_cache/real_zh_1.wav", dtype="float32")
rj, _ = sf.read("spike/audio_cache/real_ja_1.wav", dtype="float32")
hyp_en = str(model.recognize(r1, sample_rate=sr))
hyp_zh = str(model.recognize(rz, sample_rate=sr))
hyp_ja = str(model.recognize(rj, sample_rate=sr))

vp = wait_and_sample_vram(0.4)
rp = process_ram_mb()
del model; gc.collect()
va = wait_and_sample_vram(0.8)
ra = process_ram_mb()

print("WHISPER_JSON:" + json.dumps({
    "model": model_name, "quant": quant, "ep": ep,
    "load_ms": round(load_ms, 1), "lat_full_ms": round(lat_full, 1), "lat_2_5s_ms": round(lat_25, 1),
    "rtf": round((lat_full/1000)/(len(wav_a)/sr), 4),
    "wer_sapi_a": round(compute_wer(manifest["sapi_spk_a"]["text"], hyp_a), 4),
    "hyp_sapi_a": hyp_a, "hyp_real_en": hyp_en, "hyp_real_zh": hyp_zh, "hyp_real_ja": hyp_ja,
    "vram_before": vb["gpu_total_vram_mb"], "vram_peak": vp["gpu_total_vram_mb"], "vram_after": va["gpu_total_vram_mb"],
    "vram_delta_mb": round((vp["gpu_total_vram_mb"] or 0) - (vb["gpu_total_vram_mb"] or 0), 1),
    "ram_before_mb": round(rb, 1), "ram_peak_mb": round(rp, 1), "ram_after_mb": round(ra, 1)
}, ensure_ascii=False))
