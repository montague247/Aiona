# Worker Protocols, IPC & Unified Configuration (`Aiona.Workers`)

Aiona runs **C# .NET 10** as the persistent Brain coordinator alongside specialized Python/ONNX audio and ML workers ([services/wakeword](file:///Users/vwkvvt8/Projects/Aiona/services/wakeword), [services/speaker](file:///Users/vwkvvt8/Projects/Aiona/services/speaker), [services/ui/stt.py](file:///Users/vwkvvt8/Projects/Aiona/services/ui/stt.py), [services/tts](file:///Users/vwkvvt8/Projects/Aiona/services/tts)). This document defines how the Brain supervises, streams data with, configures, and traces those workers.

---

## 1. Transport & IPC Strategy

| Traffic Type | Recommended Transport | Rationale |
|---|---|---|
| **High-rate PCM Audio & FFT Corona Streams** (16 kHz / 24 kHz audio, 25 Hz Corona telemetry) | **gRPC Bidirectional Streaming** over **Unix Domain Sockets (macOS/Linux)** / Named Pipes (Windows) — or local **WebSocket** binary frames | Low overhead, zero TCP port collisions, full-duplex cancellation (`CancellationToken`), clean Protobuf framing |
| **Control RPCs** (`LoadModel`, `StartEnrollment`, `ListVoices`, `Health`) | **gRPC Unary** or local HTTP/JSON over UDS | Strongly typed contracts, easy CLI & health probing |
| **UI Frontends** (Web Console, PySide6 Desktop, Mobile) | **ASP.NET Core SignalR + REST/SSE** (`Aiona.Host`) | Reconnect-safe live state push, multiplexed Corona frames, backwards-compatible `/api/*` endpoints during migration |

---

## 2. Worker Contracts Mapped to Existing Services

Each existing Python service becomes a small standalone worker (supervised by `Aiona.Workers` inside `.venv`) while keeping existing CLI entry points (`scripts/*.sh`) working unchanged:

### 1. `WakewordWorker` (`services/wakeword`)
- **Stream**: Brain/AudioEdge sends 80 ms (`1280` samples @ 16 kHz int16) frames -> Worker returns `WakewordDetection(modelId, phrase, score, timestampUtc)`.
- **RPCs**: `LoadModel(modelNameOrPath)`, `ListModels()`, `Reset()`.
- **Note**: Uses existing `list_available_models()` & portable stem normalization (`aiona`, `aiona_de`, `hey_jarvis`).

### 2. `SpeakerWorker` (`services/speaker`)
- **Stream**: Brain sends active speech frames -> Worker runs Silero VAD + `WeSpeaker` ResNet34-LM and emits `SpeakerEvent(speakerId, score, margin, stage, activeSpeakers[])`.
- **RPCs**: `EnrollBegin(name, samples, language)`, `EnrollCaptureSample()`, `EnrollResolveWarning(keep)`, `RemoveSpeaker(name)`, `ReloadProfiles()`.
- **Data Ownership**: `profiles.json` + reference recordings remain readable for `Chatterbox` zero-shot prompts and speaker-gated memory access.

### 3. `SttWorker` (`services/ui/stt.py`)
- **RPC / Stream**: Brain sends completed utterance PCM (post-wakeword audio only!) + candidate languages (`"de,en"`) -> Worker returns `TranscriptResult(text, detectedLanguage, confidence, durationMs)`.
- **Future Streaming Mode**: Partial hypotheses (`PartialTranscript`) for speculative memory pre-fetching before the user finishes speaking.

### 4. `TtsWorker` (`services/tts`)
- **Server-Streaming RPC**: Brain sends `SpeakRequest(turnId, sentenceId, text, voiceSpec, lengthScale, chatterboxPrompt, exaggeration, cfgWeight, temperature)` -> Worker streams back:
  - `AudioChunk(pcmFloat32[], sampleRate)`
  - `CoronaFrame(outputLevel, outputDbfs, fftBands[24])`
  - `PlaybackCompleted(completed, durationSec)`
- **Cancellation**: Cancelling the gRPC stream immediately sets `stop_event` on active synthesis/playback for sub-100 ms barge-in.

---

## 3. Process Supervision & Lifecycle (`Aiona.Workers`)

`WorkerSupervisor` (`IHostedService` in `.NET 10`):
1. Discovers Python interpreter from `.venv/bin/python` (respecting `Charon/scripts/activate_env.sh` conventions).
2. Starts enabled local workers with dedicated UDS sockets under `<repo>/run/` (or `.NET Aspire` service discovery in dev).
3. Monitors `/healthz` / gRPC Health Checking Protocol every 5s with exponential backoff restarts on crash.
4. Supports **Lazy / On-Demand Loading**: e.g., loads heavy `Chatterbox Multilingual V3` only on first Chatterbox request or if configured in `tts.voice`, freeing RAM if unused.

---

## 4. Unified Configuration Target (`config/aiona.brain.json`)

All existing settings from [config/ui.json](file:///Users/vwkvvt8/Projects/Aiona/config/ui.json) migrate cleanly into a structured root config consumed by `Aiona.Host` (`IOptionsMonitor<BrainOptions>` for hot-reload!):

```jsonc
{
  "host": { "bind": "127.0.0.1", "port": 8765, "telemetry": "otlp://127.0.0.1:4317" },
  "session": {
    "inactivity_timeout_seconds": 60,
    "start_in_standby": true,
    "language_lock": ["de", "en"],
    "barge_in_enabled": true
  },
  "workers": {
    "mode": "supervised-uds",
    "python_executable": ".venv/bin/python",
    "socket_dir": "run/sockets"
  },
  "llm": {
    "primary": { "provider": "ollama", "base_url": "http://127.0.0.1:11434", "model": "gpt-oss:20b" },
    "router": { "provider": "ollama", "model": "qwen3:4b" },
    "embeddings": { "provider": "ollama", "model": "bge-m3" },
    "cloud_fallback": { "enabled": false, "redact_pii": true }
  },
  "memory": {
    "sqlite_path": "data/aiona_memory.db",
    "encrypt_at_rest": true,
    "episodic_recall_limit": 6,
    "semantic_recall_limit": 8,
    "consolidation_idle_minutes": 30
  },
  "tools": {
    "max_tools_per_turn": 10,
    "require_spoken_confirm_tier": 2,
    "mcp_servers": {}
  },
  "speech": {
    "wakeword": { "model": "aiona", "threshold": 0.5 },
    "speaker": { "model": "wespeaker-resnet34-lm", "threshold": 0.55 },
    "stt": { "model": "whisper-base", "language_candidates": "de,en" },
    "tts": {
      "voice": "de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx",
      "chatterbox_audio_prompts_by_language": { "de": "preset:amy" },
      "chatterbox_exaggeration": 0.5,
      "chatterbox_cfg_weight": 0.5,
      "chatterbox_temperature": 0.8
    }
  }
}
```

---

## 5. End-to-End Observability (OpenTelemetry)

Every voice interaction receives a correlation ID (`TraceId` / `TurnId`):
- **Traces**: Measure exact stage latencies per turn (`VAD End -> STT -> Memory Recall -> LLM First Token -> TTS First Audio -> Playback Done`).
- **Structured Logs**: Unify Brain & Python worker events into the collapsible UI Debug Log (`source`: `brain`, `memory`, `tool`, `llm`, `wakeword`, `speaker`, `stt`, `tts`, `system`).
- **Metrics**: Track wake-word false triggers, speaker match margins, LLM tokens/sec, tool error rates, and memory hit rates.

---

## 6. Implementation Status (~50%)

| Area | Status | Notes |
|---|---|---|
| `WakewordWorker` (`services/wakeword/worker.py` + `PythonWakewordWorker` + `InMemoryWakewordWorker`) | **Implemented (85%)** | Headless stdin/stdout JSON-Lines worker supervision with exponential backoff, model reload, reset, and `POST /api/wakeword` |
| Matching-Only Audio Archive (`audio_archive.py` + `WakewordAudioArchiveStore`) | **Implemented (90%)** | Configurable via `AudioArchiveOptions` (`DEV=true`, otherwise `false`); WAV + JSON capture & `/api/audio-archive*` APIs live |
| `CrossPlatformWorkerSupervisor` & Endpoint Discovery | **Implemented (60%)** | Cross-platform UDS/Named Pipe descriptors + live thread-safe `ReportStatus(...)` exposed on `/api/workers` |
| `SpeakerWorker`, `SttWorker`, & `TtsWorker` Brain IPC Streaming | **Partial / Stubbed (15%)** | Standalone Python modules exist; `.NET` currently stubs `InMemoryTtsWorker` while UDS/gRPC audio streaming for Speaker/STT/TTS is next |
| `OpenTelemetry` OTLP Exporter & Hot-Reload `IOptionsMonitor<BrainOptions>` | **Planned (10%)** | Serilog structured logging and `BrainOptions` AOT JSON loading are live; OTLP traces/metrics and hot-reload remaining |
