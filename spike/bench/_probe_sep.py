import gc, json, sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort, soundfile as sf
sys.path.insert(0, "spike/bench")
from metrics import CACHE_ROOT, wait_and_sample_vram, query_gpu_vram_mb, process_ram_mb

mode, ep = sys.argv[1], sys.argv[2]
wav, sr = sf.read("spike/audio_cache/mix_real_100pct_0db.wav", dtype="float32")
chunk4s = wav[:64000]  # 4.0 seconds

so = ort.SessionOptions()
if ep == "DmlExecutionProvider":
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

vb = query_gpu_vram_mb()
rb = process_ram_mb()
t_load = time.perf_counter()
if mode == "convtasnet":
    p = CACHE_ROOT / "welcomyou__convtasnet-libri2mix-16k-onnx" / "convtasnet_16k.onnx"
    sess = ort.InferenceSession(str(p), sess_options=so, providers=[ep, "CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    x = chunk4s[np.newaxis, :].astype(np.float32)
else:
    p = CACHE_ROOT / "iazShadow__mossformer2-ss-16k-onnx" / "mossformer2_ss_16k.onnx"
    sess = ort.InferenceSession(str(p), sess_options=so, providers=[ep, "CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    # Pad to 32*256*8 + 8 = 65544? Test exact frame length: earlier 32000 gave 3999 (stride 8, len=T/8-1),
    # so 16*256 = 4096 frames -> (4096+1)*8 = 32776 samples (~2.05s) or 30*256 = 7680 -> (7680+1)*8 = 61448 (~3.84s)
    pad_len = (30 * 256 + 1) * 8
    buf = np.zeros(pad_len, dtype=np.float32)
    buf[:min(len(chunk4s), pad_len)] = chunk4s[:min(len(chunk4s), pad_len)]
    x = buf[np.newaxis, :]
load_ms = (time.perf_counter() - t_load) * 1000.0

_ = sess.run(None, {in_name: x})
t0 = time.perf_counter()
out = sess.run(None, {in_name: x})[0]
lat_ms = (time.perf_counter() - t0) * 1000.0
vp = wait_and_sample_vram(0.3)
rp = process_ram_mb()
active = sess.get_providers()[0]
del sess; gc.collect()
va = wait_and_sample_vram(0.5)

print("SEP_JSON:" + json.dumps({
    "model": mode, "ep_req": ep, "ep_active": active, "chunk_s": round(x.shape[1]/16000.0, 2),
    "load_ms": round(load_ms, 1), "lat_ms": round(lat_ms, 1), "rtf": round((lat_ms/1000)/(x.shape[1]/16000), 4),
    "out_shape": list(out.shape),
    "vram_before": vb["gpu_total_vram_mb"], "vram_peak": vp["gpu_total_vram_mb"], "vram_after": va["gpu_total_vram_mb"],
    "vram_delta_mb": round((vp["gpu_total_vram_mb"] or 0) - (vb["gpu_total_vram_mb"] or 0), 1),
    "ram_delta_mb": round(rp - rb, 1)
}))
