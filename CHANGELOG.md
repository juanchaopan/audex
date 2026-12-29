# Changelog

All notable changes to Audex will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.1] - 2026-12-29

### Fixed

- fix(catalog): pin available Parakeet-TDT 0.6B v3 revision and check pinned downloads (#44)
- fix(cuda): pin the published CUDA archive sizes (#42)

## [0.7.0] - 2026-12-28

### Added

- feat(gpu): dynamic GPU detection and on-demand CUDA runtime pack (#38)

## [0.6.0] - 2026-12-21

### Added

- feat(asr): add high-accuracy English and large-GPU ASR models to catalog (#31)

## [0.5.1] - 2026-12-21

### Fixed

- fix(inference): eliminate Auto-listen standby and ONNX worker CPU spikes (#30)
- fix(pipeline): prevent non-speech triggers and repetitive hallucinations (#29)

## [0.5.0] - 2026-12-16

### Added

- feat(audio): suppress speaker-to-mic echo bleed and use neutral multi-speaker labels (#20)
- feat(ui): polish overlay, Zipformer casing, CJK summaries, tray icon, and save click (#19)

### Fixed

- fix(audio): track per-source AEC epochs to eliminate loopback test flake (#25)
- fix(inference): Whisper hybrid DirectML, auto-lang, fallback notices, and noise filter (#22)

## [0.4.0] - 2026-12-15

### Added

- feat(installer): add interactive MSI wizard, embedded icon, and clean close (#15)

## [0.3.0] - 2026-12-15

### Added

- feat(models): auto-download Silero VAD, split Models lists, and fix Settings HiDPI (#12)

## [0.2.0] - 2026-12-14

### Added

- feat(app): auto-start listening on launch when required models are installed (#8)

### Fixed

- fix(desktop): fix launch console, window icon, VPN downloads, and Models status (#7)

## [0.1.0] - 2026-12-14

### Added

- feat(mvp): deliver Audex Windows desktop MVP (#4)
