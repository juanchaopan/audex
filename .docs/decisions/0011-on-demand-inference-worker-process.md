# ADR 0011: On-Demand Child Inference Worker Process for True 0 MB Idle VRAM

## Context

Audex's formal resource metric requires idle resident RAM `<= 150 MB`, idle CPU `<= 2%`, and idle GPU VRAM releasable to `0 MB` in auto-listen mode. Spike `#3` demonstrated empirically that dropping an in-process `ort::Session` on Windows still retains ~84–85 MB of DirectML/D3D12 driver context or ~185–203 MB of CUDA driver context inside the hosting process until process termination.

## Options Compared

1. **On-demand child worker (`audex.exe --inference-worker`)**: The resident parent process hosts the Win32 system tray, Settings UI, subtitle overlay, dual-source WASAPI capture, and CPU-only `Silero VAD v6.3` (~34 MB RAM, ~0.11% CPU, `0 MB` VRAM). When speech begins (or Always-on listening is enabled), the parent spawns `audex.exe --inference-worker` and exchanges control/audio/transcript frames over anonymous stdin/stdout pipes. After the configurable idle timeout elapses, the worker exits cleanly, releasing 100% of GPU driver contexts and model RAM.
2. **In-process `ort::Session` lifecycle**: Simpler single-process execution with no IPC serialization, but fails the `0 MB` idle VRAM metric whenever DirectML or CUDA has been used during the app's lifetime.

## Decision

Run active ASR, remote diarization, and `Conv-TasNet` overlap separation inside an **on-demand child worker (`audex.exe --inference-worker`)** controlled by the resident parent over anonymous stdio pipes, and exit the worker upon idle timeout or listening stop.

## Reasons

- Guarantees true `0 MB` idle VRAM release across both DirectML and CUDA drivers because OS process teardown reclaims the entire GPU context.
- Keeps the all-day resident tray + VAD process well below the `<= 150 MB` RAM budget (~34 MB measured in Spike `#3`).
- Isolates native ONNX/GPU crashes: if a GPU driver reset or malformed model crashes the worker, the resident tray app survives, surfaces a clear English error, and can restart the worker or fall back to CPU.
- Reuses the same single standalone `audex.exe` binary without shipping a second executable.

## Costs

- Introduces a versioned, length-prefixed JSON + binary PCM stdio IPC protocol and child-process supervision (startup handshake, clean shutdown, crash recovery).
- Adds a small cold-start delay on first speech onset after an idle period (masked by pre-speech audio ring-buffering in the parent so no spoken words are dropped).

## When to Revisit

- If future Windows DirectML/CUDA ONNX Runtime releases support full in-process device-context teardown returning GPU memory to `0 MB` without process exit.

Last changed: #4 (2026-12-14)
