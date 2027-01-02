# Development Guide

## Structure

C# projects and Python services live side by side at the repository root so `.NET` (`src/`) and Python (`services/`) tooling remain cleanly isolated while sharing `config/`, `models/`, and `scripts/`:

```text
Aiona/
├── config/
│   ├── ai_registry.json         # Sanitized registry of AI providers, models & routing roles
│   ├── wakeword_training.json   # Global, language/region, and model training config
│   └── ui.json                  # Testing UI, wakeword, speaker, STT, Ollama & TTS config
├── docs/
│   ├── ARCHITECTURE.md          # Target C# .NET 10 "Brain" coordinator architecture & roadmap
│   ├── MEMORY.md                # 6-tier cognitive memory model, hybrid search & privacy scopes
│   ├── TOOLING.md               # Tooling, MCP host, risk tiers & voice UX
│   ├── PROTOCOLS.md             # Brain <-> Python/ONNX worker IPC contracts & unified config
│   └── FUTURE_IDEAS.md          # Barge-in, earcons, satellites, active learning & eval backlog
├── src/
│   ├── Aiona.slnx               # .NET 10 solution
│   ├── Aiona.Core/              # Domain types, AOT JSON context, Serilog, platform & Charon crypto
│   ├── Aiona.Memory/            # 6-tier cognitive memory + SQLite FTS5 & SIMD vector retrieval
│   ├── Aiona.Llm/               # AI registry routing, Ollama streaming client & sentence chunking
│   ├── Aiona.Tools/             # Tool registry, MCP contracts & speaker-gated policy evaluator
│   ├── Aiona.Workers/           # Cross-platform IPC contracts & Charon.Hosting worker supervisor
│   ├── Aiona.Brain/             # Central stateful Brain coordinator & barge-in orchestrator
│   ├── Aiona.Host/              # NativeAOT ASP.NET Core minimal API + SSE host
│   └── Aiona.Console/           # NativeAOT CLI (`doctor`, `registry`, `demo`)
├── tests/
│   └── Aiona.Tests/             # xUnit suite for Brain, 6-tier Memory, Tools & AI Registry
├── services/
│   ├── wakeword/
│   │   ├── __init__.py
│   │   ├── __main__.py          # Entry point for `python -m wakeword`
│   │   ├── train_model.py       # Config-driven openWakeWord ONNX trainer
│   │   └── test_model.py        # Interactive / CLI wake-word microphone tester
│   ├── speaker/
│   │   ├── __init__.py
│   │   ├── __main__.py          # Entry point for `python -m speaker`
│   │   ├── common.py            # Speaker ONNX models, Silero VAD, and profile store
│   │   ├── register.py          # Guided voice enrollment & profile management CLI
│   │   └── identify.py          # Continuous microphone / WAV speaker identifier
│   ├── tts/
│   │   ├── __init__.py
│   │   ├── __main__.py          # Entry point for `python -m tts`
│   │   ├── speak.py             # Unified Piper + Chatterbox Multilingual V3 TTS service & CLI
│   │   └── chatterbox_engine.py # In-process Chatterbox Multilingual V3 engine
│   └── ui/
│       ├── __init__.py
│       ├── __main__.py          # Entry point for `python -m ui`
│       ├── config.py            # Loader for config/ui.json
│       ├── stt.py               # sherpa-onnx Whisper STT wrapper
│       ├── ollama_client.py     # Local Ollama HTTP client
│       ├── engine.py            # Standby/active state machine, audio & registration loop
│       ├── server.py            # HTTP + SSE server for Web UI & API
│       ├── desktop.py           # Native PySide6 desktop UI frontend with Corona visualizer
│       ├── app.py               # CLI entry point for UI service (`--ui web|pyside6`)
│       └── web/                 # Harmonic HTML/CSS/JS testing interface with Corona canvas
├── models/
│   ├── wakeword/                # Pre-trained & custom .onnx wake-word models (e.g. aiona.onnx)
│   ├── speaker/                 # Downloaded speaker ONNX models, profiles.json & clips (gitignored)
│   ├── stt/                     # Downloaded sherpa-onnx Whisper STT models (gitignored)
│   ├── piper_voices/            # Cached Piper TTS voices (downloaded on demand, gitignored)
│   ├── chatterbox/              # Cached Chatterbox Multilingual V3 checkpoints (gitignored)
│   └── training/                # Cached RIR, ESC-50 noise, and FP validation datasets (gitignored)
├── scripts/
│   ├── train_model.sh           # Activates .venv, installs training deps, runs train_model.py
│   ├── register_speaker.sh      # Activates .venv, ensures speaker deps, runs register.py
│   ├── identify_speaker.sh      # Activates .venv, ensures speaker deps, runs identify.py
│   ├── tts.sh                   # Activates .venv, ensures TTS deps, runs speak.py
│   └── ui.sh                    # Activates .venv, ensures UI deps, runs services/ui/app.py
├── lists/                       # Homebrew formula & cask snapshots
├── .github/workflows/           # CI/CD, CodeQL, and SemVer release workflows
├── Charon/                      # Shared submodule (scripts/activate_env.sh, update_dev.sh)
├── Directory.Build.props        # Shared NuGet metadata & Nerdbank.GitVersioning setup
├── version.json                 # Global SemVer major.minor.patch configuration
├── release.sh                   # Interactive SemVer release & tag helper
├── BANNER                       # ASCII banner printed by Charon/scripts/activate_env.sh
└── update_dev.sh                # Full local environment update (.venv, Python, Homebrew, .NET)
```

---

## Environment Setup

Activate the project's Python virtual environment (`.venv`) using the shared Charon script:

```bash
source Charon/scripts/activate_env.sh
```

This selects a compatible Python interpreter (`>=3.10,<3.15`, e.g., Python 3.13 for `onnxruntime` compatibility), configures `.venv/pip.conf` to use the public PyPI registry (`https://pypi.org/simple`) for this project only, upgrades `pip`, and prints the local `BANNER`. Run `deactivate` to leave the virtual environment.

To install/upgrade all runtime Python packages and system/`.NET` dependencies in one step:

```bash
./update_dev.sh
```

---

## Configuring Wake-Word Models

Training is configured in [config/wakeword_training.json](config/wakeword_training.json) (JSON and YAML `.yaml`/`.yml` files are supported via `--config`). Settings inherit and merge in order from general to specific:

```text
global -> languages.<base> -> languages.<region> -> model -> model.languages.<code> -> CLI flags
```

1. **`global`** — Shared defaults applied to all models:
   - Directories: `models_dir` (`models/wakeword`), `voices_dir` (`models/piper_voices`), `training_dir` (`models/training`).
   - Phrase defaults: `phrase` (`"aiona"`), `positive_variants` (supports `{phrase}` and `{Phrase}` templates; if omitted, variants are generated automatically from the resolved phrase).
   - Synthesis & augmentation: `positive_samples` (`2000`), `negative_samples` (`3000`), `augmentation_rounds` (`6`).
   - Classifier & schedule: `layer_dim` (`128`), `n_blocks` (`2`), `dropout` (`0.1`), `epochs` (`50`), `batch_size` (`128`), `lr` (`0.0003`), `max_negative_weight` (`4.0`), `target_fp_per_hour` (`0.2`), `skip_external_datasets` (`false`), `seed` (`42`).
   - Chatterbox Multilingual V3 synthesis: `chatterbox_mode` (`"auto"`, `"on"`, or `"off"`), `chatterbox_cache_dir` (`"models/chatterbox"`), `chatterbox_device` (`"auto"`), `chatterbox_ratio` (`0.05`), `chatterbox_max_samples` (`120`, `0` for uncapped), `chatterbox_audio_prompts` (`["models/speaker/recordings"]`), `chatterbox_female_weight` (`0.75`, blending generated female reference voices into the Chatterbox prompt pool), `chatterbox_exaggeration` (`0.5`), `chatterbox_cfg_weight` (`0.5`), `chatterbox_temperature` (`0.8`). When `chatterbox_mode` is `"auto"`, Chatterbox automatically supplements Piper clips whenever `chatterbox-tts` is installed, weights are cached locally, and the language is supported (explicit `"chatterbox-v3:<lang>"` entries in `voices`/`extra_voices` are also supported).
2. **`languages`** — Reusable language and region presets (e.g., `de`, `en`, `en_US`, `en_GB`). Region codes automatically inherit unset keys from their base language (e.g., `en_US` inherits `negative_phrases` and `positive_variants` from `en`):
   - `voices`: List of voice `.onnx` paths from `rhasspy/piper-voices`.
   - `phrase`: Optional language/region-specific phrase spelling (overrides `global.phrase`, unless overridden by `model.phrase`, `model.languages.<code>.phrase`, or `--phrase`).
   - `positive_variants`: Optional language/region-specific variants (supports `{phrase}` / `{Phrase}`).
   - `negative_phrases`: Phonetically similar words and conversational negatives (also supports `{phrase}` / `{Phrase}`).
   - `weight`: Optional default sampling/loss weight.
   - `extra_voices`, `extra_positive_variants`, `extra_negative_phrases`: Additive lists appended to inherited values instead of replacing them.
3. **`models`** — List of wake-word models to train. Each entry defines:
   - `name`: Identifier used for CLI selection (`--model <name>`) and default output filename; supports `{phrase}` and `{Phrase}` templates (e.g., `"{phrase}"`, `"{phrase}_de"`).
   - `enabled`: Optional boolean (`true` by default when omitted). Disabled entries are skipped unless explicitly selected with `--model`.
   - `output`: Optional destination `.onnx` path (supports `{phrase}`/`{Phrase}`). When omitted, defaults to `<models_dir>/<name>.onnx`.
   - `phrase`: Optional model-level wake phrase (inherits `global.phrase` if omitted, or falls back to `name`).
   - `languages`: Mapping of language/region codes to `{ "weight": <float>, ... }` (or `{}` to inherit defaults). If `weight` is omitted for one or more languages in a model, the remaining weight (`1.0 - sum(explicit weights)`) is evenly distributed across them (e.g., `de: 0.8` plus two languages without `weight` gives `0.1` each; omitting all weights splits `1.0` equally).
   - Any `global` key can also be overridden directly on an individual model entry.

Example adding a region-specific model with a custom phrase alongside `aiona`:

```json
{
  "name": "jarvis-en-gb",
  "enabled": true,
  "phrase": "hey jarvis",
  "epochs": 40,
  "languages": {
    "en_GB": {
      "weight": 1.0,
      "extra_negative_phrases": ["hey travis", "hey marcus"]
    }
  }
}
```

Because `output` is omitted above, it writes to `models/wakeword/jarvis-en-gb.onnx` and `en_GB` inherits `negative_phrases` and `positive_variants` from `en`.

---

## Training Models

Run the wrapper script to activate `.venv`, install/upgrade training dependencies (`piper-tts`, `torch`, `onnx`, `onnxscript`, `huggingface-hub`, `pyyaml`, etc.), and execute [services/wakeword/train_model.py](services/wakeword/train_model.py):

```bash
# Train all enabled models in config/wakeword_training.json
./scripts/train_model.sh
```

During training, `train_model.py`:
- Synthesizes positive and adversarial negative clips across the configured language/region weights using Piper TTS, optionally supplemented (or replaced) by Chatterbox Multilingual V3 neural TTS with varied prosody and optional speaker reference recordings (`chatterbox_cache/` stores synthesized WAVs for instant reuse across models).
- Augments clips with MIT environmental room impulse responses (`davidscripka/MIT_environmental_impulse_responses`), ESC-50 background noise, pitch/tempo perturbation, and microphone bandpass filtering.
- Incorporates real speech and music negatives (`validation_set_features.npy` from `davidscripka/openwakeword_features`), reserving 30% for false-positives-per-hour (`val_fp_hr`) validation.
- Runs 3-stage training with hard-example mining, dynamic negative-weight escalation, and top-checkpoint averaging, then exports and verifies the resulting `.onnx` model.

### Common Training Options

```bash
# List all models defined in the config file
.venv/bin/python services/wakeword/train_model.py --list-models

# Refresh the 'languages' catalog in config from rhasspy/piper-voices (preserving overrides)
.venv/bin/python services/wakeword/train_model.py --update-languages

# Train a specific model from the config (or a custom config file)
./scripts/train_model.sh --model aiona
./scripts/train_model.sh --config path/to/config.json --model jarvis-en-gb

# Override phrase, max voices per language, or hyperparameters from the CLI
./scripts/train_model.sh --model aiona --phrase "aiona" --max-voices 8 --epochs 60

# Fast offline smoke run without downloading MIT RIR / ESC-50 / FP datasets
./scripts/train_model.sh --model aiona --skip-external-datasets --positive-samples 50 --negative-samples 80 --augmentation-rounds 2 --epochs 15 --output /tmp/test_aiona.onnx
```

---

## Testing Models

Use [services/wakeword/test_model.py](services/wakeword/test_model.py) to test either custom models in `models/wakeword/` (such as `aiona.onnx`) or pre-trained `openWakeWord` models (`alexa`, `hey mycroft`, `hey jarvis`, `hey rhasspy`, `timer`, `weather`):

```bash
source Charon/scripts/activate_env.sh

# Interactive model picker (press Enter to select default 'hey jarvis')
python services/wakeword/test_model.py

# Test the custom 'aiona' model
python services/wakeword/test_model.py aiona

# Test a pre-trained model continuously with custom threshold/debounce
python services/wakeword/test_model.py "hey jarvis" --continuous --threshold 0.5 --debounce 2.0

# Test via package module or explicit .onnx path
PYTHONPATH=services python -m wakeword -m models/wakeword/aiona.onnx
```

### Useful Test Options

- `model` / `-m`, `--model`: Model name (`aiona`, `"hey jarvis"`, `alexa`, etc.) or path to a `.onnx` file.
- `--models-dir`: Directory for downloaded/local wake-word models (default: `models/wakeword`).
- `--threshold`: Detection confidence threshold in `(0, 1]` (default: `0.5`).
- `--debounce`: Minimum seconds between repeated detections (default: `2.0`).
- `--device`: Optional `sounddevice` input device index or name.
- `--continuous`: Keep listening after an activation instead of exiting on the first match.

---

## Speaker Registration & Continuous Identification

The [services/speaker](services/speaker) package provides text-independent speaker enrollment and continuous real-time identification powered by `sherpa-onnx` ONNX speaker embeddings and Silero VAD (`models/speaker/`).

### Registering a Speaker

Use [scripts/register_speaker.sh](scripts/register_speaker.sh) to launch the guided enrollment wizard (activates `.venv`, ensures `sherpa-onnx` & audio dependencies are installed, downloads the default `wespeaker-resnet34-lm` ONNX model if needed, and walks you through recording calibration speech samples):

```bash
# Interactive guided registration (prompts for name and 4 speech samples)
./scripts/register_speaker.sh

# Pre-specify speaker name, prompt language (mixed/de/en), and sample count
./scripts/register_speaker.sh "Dirk" --language de --samples 4

# Non-interactive enrollment from existing WAV files
./scripts/register_speaker.sh "Alice" --from-files clip1.wav clip2.wav

# List, recompute for another embedding model, or remove registered speakers
./scripts/register_speaker.sh --list
./scripts/register_speaker.sh --recompute --model 3dspeaker-campplus
./scripts/register_speaker.sh --remove "Alice"
```

Registered voice embeddings and 16 kHz enrollment clips are stored locally under `models/speaker/` (`profiles.json` and `recordings/`), which is gitignored. Saving the enrollment clips allows seamless model switching or `--recompute` across built-in presets (`wespeaker-resnet34-lm`, `3dspeaker-campplus`, `3dspeaker-eres2net`, `wespeaker-cam++`, `nemo-titanet-small`, `nemo-titanet-large`, `wespeaker-resnet293-lm`, or any custom `.onnx` path).

### Identifying Speakers Continuously

Use [scripts/identify_speaker.sh](scripts/identify_speaker.sh) to listen continuously on the microphone and print live interim (`[LIVE]`) and completed utterance (`[FINAL]`) speaker matches with cosine similarity scores and second-best margins:

```bash
# Continuous live microphone speaker identification
./scripts/identify_speaker.sh

# Tune similarity threshold, margin, or select a different model / audio device
./scripts/identify_speaker.sh --threshold 0.55 --min-margin 0.03 --model wespeaker-resnet34-lm
./scripts/identify_speaker.sh --list-devices

# Test identification on a recorded WAV file or output structured JSON lines
./scripts/identify_speaker.sh --audio-file path/to/sample.wav
./scripts/identify_speaker.sh --json

# Or invoke directly via Python inside the activated environment
PYTHONPATH=services python -m speaker identify --threshold 0.55
```

---

## TTS Testing Service (Piper & Chatterbox Multilingual V3)

Use [scripts/tts.sh](scripts/tts.sh) (wrapping [services/tts/speak.py](services/tts/speak.py)) to test either **Piper** voices or **Chatterbox Multilingual V3** (`t3_model="v3"`, 23 languages + optional voice-cloning reference WAV):

```bash
# List available Piper & Chatterbox V3 presets and download status
./scripts/tts.sh --list-voices

# Speak text aloud with Piper (downloads voice on demand into models/piper_voices/)
./scripts/tts.sh "Hallo, ich bin Aiona." --voice de-thorsten

# Speak or synthesize WAV using Chatterbox Multilingual V3 (runs directly in .venv)
./scripts/tts.sh "Hallo, ich spreche jetzt mit Chatterbox V3." --voice chatterbox-v3:de
./scripts/tts.sh "Hello from Chatterbox V3." --voice chatterbox-v3:en --prompt-wav models/speaker/recordings/dirk/sample_001.wav -o /tmp/cb.wav --no-play

# Synthesize to a WAV file without playback, or enter interactive mode
./scripts/tts.sh "Testing English voice output." --voice en-lessac -o /tmp/test.wav --no-play
./scripts/tts.sh
```

Chatterbox Multilingual V3 can also be selected directly in the Web/PySide6 UI voice selector (`Chatterbox Multilingual V3 (German)` / `chatterbox-v3:de`, etc.) or configured as default in [config/ui.json](config/ui.json).

---

## Interactive Testing UI (`ui`)

Use [scripts/ui.sh](scripts/ui.sh) (configured via [config/ui.json](config/ui.json)) to launch either the Web UI (`--ui web`, default) or the native desktop **PySide6** UI (`--ui pyside6` / `--ui desktop`):

```bash
# Launch Web UI (defaults to standby listening for wake word 'aiona', 1-minute inactivity timeout)
./scripts/ui.sh

# Launch native PySide6 desktop UI
./scripts/ui.sh --ui pyside6

# Customize config path, port, Ollama model, wake word, or start directly in active mode
./scripts/ui.sh --config config/ui.json --port 8765 --wakeword aiona --active

# Headless / text-only test mode without microphone capture
./scripts/ui.sh --no-mic --no-browser
```

Both UIs share the same backend orchestration and include:
- **Output Voice Corona Visualization**: Real-time radial corona visualizer (HTML5 `<canvas>` in Web UI, custom `QPainter` widget in PySide6) driven by live TTS output FFT frequency bands and loudness.
- **Standby & 1-Minute Timeout**: Waits for `aiona` (or any selected wake-word model) and returns automatically to standby after 1 minute of inactivity (`inactivity_timeout_seconds` in [config/ui.json](config/ui.json); runtime UI changes to wakeword, Ollama model, and TTS settings also persist back to `config/ui.json`).
- **Continuous Speaker Identification**: Highlights the live and recently detected speakers with similarity scores and margins.
- **Guided Speaker Registration**: Modal wizard (`Register User`) to enroll new voice profiles directly through the UI.
- **STT → Ollama → TTS Pipeline**: Transcribes spoken utterances with `sherpa-onnx` Whisper, sends them with speaker attribution to local Ollama, and speaks replies via [services/tts](services/tts).
- **TTS Test Bench & Live Debug Log**: Standalone voice/speed testing plus a timestamped, source-filtered log (`user`, `ai`, `speaker`, `wakeword`, `stt`, `tts`, `register`, `system`).

---

## .NET 10 Brain CLI & Host (`Aiona.Console` & `Aiona.Host`)

The `.NET 10` solution ([src/Aiona.slnx](src/Aiona.slnx)) builds both **Aiona.Console** (headlessly runnable CLI, output binary `Aiona`) and **Aiona.Host** (ASP.NET Core minimal API + Server-Sent Events host) with full **NativeAOT** (`<PublishAot>true</PublishAot>`) and **Serilog** console logging.

### Build & Test

```bash
# Build all .NET 10 projects in Release configuration
dotnet build src/Aiona.slnx --configuration Release

# Run the xUnit test suite (Brain FSM, 6-tier Memory, Tools, AI Registry)
dotnet test src/Aiona.slnx --configuration Release
```

### `Aiona.Console` (CLI Binary: `Aiona`)

[src/Aiona.Console/Program.cs](src/Aiona.Console/Program.cs) provides three subcommands (`doctor` is the default when no argument is passed; any unrecognized argument prints usage):

| Command | Purpose | Requires Ollama / Network? |
|---|---|---|
| `doctor` | Detects OS, CPU architecture, Raspberry Pi status, default worker Python path, IPC directory, loads [config/ai_registry.json](config/ai_registry.json), and lists discovered worker endpoints (`wakeword`, `speaker`, `stt`, `tts`). | No |
| `registry` | Validates and prints configured AI providers (privacy tier, auth method) and routing profiles from [config/ai_registry.json](config/ai_registry.json). Exits `1` if the registry file is missing. | No |
| `demo` | Runs an end-to-end offline Brain turn using an in-memory SQLite store (`:memory:`), `OfflineEchoChatClient`, `SystemDiagnosticsTool`, and `InMemoryTtsWorker`, then transitions back to `Standby`. | No |

Run via `dotnet run` from the repository root:

```bash
dotnet run --project src/Aiona.Console -- doctor
dotnet run --project src/Aiona.Console -- registry
dotnet run --project src/Aiona.Console -- demo
```

Or publish a standalone NativeAOT binary (`Aiona` on macOS/Linux, `Aiona.exe` on Windows):

```bash
dotnet publish src/Aiona.Console -c Release -o artifacts/console
./artifacts/console/Aiona doctor
./artifacts/console/Aiona registry
./artifacts/console/Aiona demo
```

> `Aiona.Console` searches up to 6 parent directories from the current working directory (and falls back to the binary's directory) for `config/ai_registry.json`.

### `Aiona.Host` (Minimal API & SSE Server)

[src/Aiona.Host/Program.cs](src/Aiona.Host/Program.cs) hosts the stateful `AionaBrainEngine` alongside SQLite 6-tier memory, the tool registry (`aiona.system.status`, `aiona.memory.forget_recent`, `aiona.memory.remind`, `aiona.speaker.register`, `aiona.speaker.list`), `WorkerSupervisorHostedService`, `BrainInactivityMonitorWorker`, and `OllamaChatClient`.

**Configuration & Runtime Paths (relative to working directory):**
- **AI Registry**: `config/ai_registry.json` (checked in working directory, then executable directory; falls back to an empty registry if missing).
- **Brain Options**: `config/aiona.json` if present, otherwise `config/ui.json`, otherwise `BrainOptions` defaults (`InactivityTimeoutSeconds = 60`, `StartInStandby = true`, `OllamaBaseUrl = "http://127.0.0.1:11434"`, `PrimaryOllamaModel = "gpt-oss:20b"`, `TtsEnabled = true`, `TtsVoice = "chatterbox-v3:de"`, `SqliteMemoryPath = "data/aiona_memory.db"`). Run from the repository root so `config/` and `data/` resolve cleanly.
- **Voice Pipeline (`STT -> Ollama -> TTS`)**: `Aiona.Host` runs live wakeword activation and continuous post-wakeword VAD+STT in `WakewordActivationHostedService` via [services/wakeword/worker.py](services/wakeword/worker.py) (`python -m wakeword --worker`). Completed STT transcripts are routed through [SpeakerRegistrationVoiceTranscriptHandler](src/Aiona.Host/Hosting/SpeakerRegistrationVoiceTranscriptHandler.cs) (`aiona.speaker.register` / `aiona.speaker.list`, or normal turns to `AionaBrainEngine.SubmitVoiceTranscriptAsync`). `AionaBrainEngine` resolves an available installed model from Ollama `/api/tags`, attaches identity, local date/time, host platform, active/registered speaker context, and 6-tier memory recall, streams the reply, and speaks sentence-by-sentence via [PythonTtsWorker](src/Aiona.Workers/Runtime/PythonTtsWorker.cs) (`python -m tts --worker`, falling back to `InMemoryTtsWorker` if disabled or Python is absent).

Run via `dotnet run` or publish as NativeAOT:

```bash
# Start on an explicit port (default ASP.NET Core address without --urls is http://localhost:5000)
dotnet run --project src/Aiona.Host -- --urls http://127.0.0.1:8765

# Or publish NativeAOT binary and run from the repository root
dotnet publish src/Aiona.Host -c Release -o artifacts/host
./artifacts/host/Aiona.Host --urls http://127.0.0.1:8765
```

**HTTP & SSE Endpoints:**

| Method & Path | Description / Payload |
|---|---|
| `GET /healthz` | Returns host status, OS platform, architecture, `isRaspberryPi`, registered `toolsCount`, and `workersCount`. |
| `GET /api/state` | Returns the current `BrainStateSnapshot` (mode, detected language, active speaker, last turn info). |
| `POST /api/mode` | Switches Brain mode. JSON body: `{"mode": "Standby" \| "ActiveListening" \| "Thinking" \| "Speaking" \| "Registering"}` (unrecognized values default to `Standby`). |
| `POST /api/chat` | Submits a text prompt to `AionaBrainEngine` (requires Ollama at `OllamaBaseUrl`). JSON body: `{"text": "...", "language": "en"}` (`language` optional). |
| `POST /api/wakeword` | Triggers wakeword activation programmatically (or from remote nodes). Optional JSON body: `{"phrase": "aiona", "modelId": "aiona", "score": 0.95, "trailingUtterance": "Hey Aiona, what time is it?"}`; returns `WakewordActivationResponse` (`state` and optional `turn`). |
| `POST /api/stt/transcribe` | Transcribes a 16-bit PCM WAV upload (raw `audio/wav` body or multipart `file`) using the configured `ISttWorker` (`OpenAiSttWorker` or `GeminiSttWorker`, requires `allowCloudFallback: true`). Optional query params: `?language=de&submit=true`. |
| `POST /api/stt/transcript` | Submits an already transcribed utterance JSON payload directly into `WakewordAudioArchiveStore` and `IVoiceTranscriptHandler`. |
| `POST /api/barge-in` | Cancels the active turn/TTS synthesis and returns the updated `BrainStateSnapshot`. |
| `GET /api/audio-archive` | Returns Audio Archive status (`active`, resolved `environment`, `archiveDirectory`, `entryCount`, `totalBytes`). |
| `GET /api/audio-archive/recent` | Lists recent archived wake-word match metadata entries (`?limit=20`, up to `100`). |
| `POST /api/speaker/register` | Invokes `aiona.speaker.register` (`Tier0ReadOnly`) to prompt for name, assign a unique `speaker_id`, return localized calibration phrases, or enroll from WAVs / live mic (`en`, `de`, `fr`, `es`). |
| `GET /api/speaker/list` | Invokes `aiona.speaker.list` (`Tier0ReadOnly`) to list registered speakers from `models/speaker/profiles.json` (`?language=en\|de`). |
| `POST /api/speaker/reload` | Sends `reload_speakers` to the running wake-word worker so updated `models/speaker/profiles.json` take effect without restarting `Aiona.Host`. |
| `GET /api/tools` | Lists registered `ToolDescriptor` definitions (`aiona.system.status`, `aiona.memory.forget_recent`, `aiona.memory.remind`, `aiona.speaker.register`, `aiona.speaker.list`). |
| `GET /api/workers` | Lists supervised worker statuses (`WorkerHealthStatus`) and platform-specific IPC endpoints. |
| `GET /api/registry` | Returns the loaded `AiRegistryDocument`. |
| `POST /api/memory/recall` | Queries `HybridMemoryRetriever`. JSON body: `{"query": "..."}`. |
| `GET /api/events` | Server-Sent Events (`text/event-stream`) emitting the initial `BrainStateSnapshot` and live state transitions (`data: <json>`). |

Quick smoke checks against a running `Aiona.Host`:

```bash
curl -s http://127.0.0.1:8765/healthz
curl -s http://127.0.0.1:8765/api/state
curl -s -X POST http://127.0.0.1:8765/api/mode -H "Content-Type: application/json" -d '{"mode":"ActiveListening"}'
curl -s -X POST http://127.0.0.1:8765/api/wakeword -H "Content-Type: application/json" -d '{"phrase":"aiona","score":0.95}'
curl -s http://127.0.0.1:8765/api/audio-archive
curl -s http://127.0.0.1:8765/api/audio-archive/recent
curl -s -X POST http://127.0.0.1:8765/api/chat -H "Content-Type: application/json" -d '{"text":"Hello Aiona, what OS are you running on?","language":"en"}'
curl -N http://127.0.0.1:8765/api/events
```

### Audio Archive (Matching Wake-Word Clips & Metadata)

When enabled, Aiona keeps a bounded RAM pre-roll buffer and saves only audio segments + JSON metadata when a wake word matches (`score >= threshold`), under `data/audio_archive/wakeword/<YYYY-MM-DD>/<event_id>.{wav,json}` (gitignored via `data/`).

- **Environment default (`enabled: null`)**: Automatically **active (`true`) in DEV** (`ASPNETCORE_ENVIRONMENT=Development`, `DOTNET_ENVIRONMENT=Development`, or `AIONA_ENV=dev`, including `dotnet run` via [launchSettings.json](src/Aiona.Host/Properties/launchSettings.json)) and **inactive (`false`) otherwise** (such as published binaries / `Production`).
- **Explicit configuration**: Override `audio_archive` in [config/ui.json](config/ui.json) or `config/aiona.json` (`"enabled": true | false`, `"archive_dir"`, `"capture_wakeword_matches"`, `"wakeword_pre_roll_seconds"`, `"max_retention_days"`), or pass `--audio-archive auto|on|off`, `--archive-dir`, and `--archive-pre-roll` to `services/wakeword`.

### Registering a Speaker in Multiple Languages (with `Aiona.Host` Running)

While `Aiona.Host` is running (e.g., on `http://127.0.0.1:8765`), you can enroll new speakers via `POST /api/speaker/register` (backed by [RegisterSpeakerTool](src/Aiona.Tools/Builtins/RegisterSpeakerTool.cs), `Tier0ReadOnly` so unregistered `Guest` callers can invoke it). Supported languages are `en`, `de`, `fr`, and `es` (including aliases such as `en-US`, `English`, `de-DE`, `German`).

1. **Start without a `name` to ask for the speaker's name and reserve a unique `speaker_id`**:

```bash
# German prompt
curl -s -X POST http://127.0.0.1:8765/api/speaker/register \
  -H "Content-Type: application/json" \
  -d '{"language":"de"}'

# English prompt
curl -s -X POST http://127.0.0.1:8765/api/speaker/register \
  -H "Content-Type: application/json" \
  -d '{"language":"en"}'
```

Response contains `status: "awaiting_name"`, `needs_name: true`, a generated unique `speaker_id` (e.g. `spk_7dcf34`), and a localized `spokenHint` asking for the speaker's name.

2. **Supply the speaker's `name` (and optional `speakerId`) to retrieve localized calibration sentences**:

```bash
curl -s -X POST http://127.0.0.1:8765/api/speaker/register \
  -H "Content-Type: application/json" \
  -d '{"name":"Anna","speakerId":"spk_7dcf34","language":"de","samples":4}'
```

This returns `status: "awaiting_samples"` with 4 German calibration sentences in `summaryJson`.

3. **Complete enrollment immediately using WAV files (`audioFiles`) or live microphone capture (`captureLive: true`)**:

```bash
# Enroll from existing 16 kHz WAV files (non-interactive)
curl -s -X POST http://127.0.0.1:8765/api/speaker/register \
  -H "Content-Type: application/json" \
  -d '{"name":"Anna","language":"de","audioFiles":["path/to/clip1.wav","path/to/clip2.wav"]}'

# Or trigger live microphone capture directly via Aiona.Host
curl -s -X POST http://127.0.0.1:8765/api/speaker/register \
  -H "Content-Type: application/json" \
  -d '{"name":"John","language":"en","captureLive":true,"samples":4}'
```

When `audioFiles` or `captureLive: true` completes, `Aiona.Host` runs [services/speaker/register.py](services/speaker/register.py) (`--speaker-id`, `--language`, `--json`), writes the unique `speaker_id` and language into `models/speaker/profiles.json` (saving WAVs under `models/speaker/recordings/<speaker_id>/`), and automatically signals the running `PythonWakewordWorker` (`reload_speakers`) so wake-word speaker identification recognizes the newly registered speaker without restarting `Aiona.Host` (you can also call `POST /api/speaker/reload` manually after external CLI registrations).

### Voice Speaker Registration, Listing & Conversational AI (`SpeakerRegistrationVoiceTranscriptHandler`)

`Aiona.Host` wires [SpeakerRegistrationVoiceTranscriptHandler](src/Aiona.Host/Hosting/SpeakerRegistrationVoiceTranscriptHandler.cs) as `IVoiceTranscriptHandler` (extending `LoggingVoiceTranscriptHandler`). Every STT transcript from live post-wakeword listening — or simulated via `POST /api/stt/transcript` / `POST /api/stt/transcribe?submit=true` — is logged and checked cleanly:

- Matching speaker registration (`aiona.speaker.register`) or listing (`aiona.speaker.list`) triggers execute the corresponding tool and speak its localized `spokenHint` via `ITtsWorker`.
- Any other spoken utterance is forwarded to `IAionaBrain.SubmitVoiceTranscriptAsync`, which recalls 6-tier memory, injects identity/time/speaker/registered-user/platform context, resolves an available installed Ollama model via `/api/tags`, streams the reply, and plays each sentence through `ITtsWorker` ([PythonTtsWorker](src/Aiona.Workers/Runtime/PythonTtsWorker.cs) -> [services/tts/worker.py](services/tts/worker.py)). Note: ensure Brain is active first (via wakeword, `POST /api/wakeword`, or `POST /api/mode {"mode":"ActiveListening"}`) before sending conversational `/api/stt/transcript` requests.

1. **Register a new user in one turn (inline name, `en` or `de`)**:
   - **English**: Say `"Register my voice as Anna"` or `"Please register a speaker named Anna"` -> invokes `aiona.speaker.register` with `{"name":"Anna","language":"en"}`.
   - **German**: Say `"Registriere mich als Dirk"` or `"Sprecher registrieren mit dem Namen Anna"` -> invokes `aiona.speaker.register` with `{"name":"Dirk","language":"de"}`.

2. **Register a new user in two turns (interactive name prompt, 2-minute window)**:
   - **Turn 1**: Say `"Please register a speaker"` (`en`) or `"Bitte meine Stimme registrieren"` (`de`). `aiona.speaker.register` runs without `name`, returns `status: "awaiting_name"` with a reserved `speaker_id`, and stores pending registration state for 2 minutes.
   - **Turn 2**: Reply with your name (1–4 words, optional intro prefix), e.g. `"My name is John"` / `"John"` (`en`) or `"Mein Name ist Lukas"` / `"Ich heiße Anna"` (`de`). The handler passes the pending `speaker_id` and `language` to `aiona.speaker.register`, which responds with localized calibration sentences (`status: "awaiting_samples"`).
   - **Cancel while pending**: Say `"Cancel"` / `"Stop"` (`en`) or `"Abbrechen"` / `"Stopp"` (`de`).

3. **List registered users (`en` or `de`)**:
   - **English voice phrases**: `"List speakers"`, `"List registered users"`, `"Show registered speakers"`, `"Who is registered?"` -> dispatches `aiona.speaker.list` (`{"language":"en"}`) and logs `[AI Tool Result] ...`.
   - **German voice phrases**: `"Liste alle Sprecher"`, `"Welche Benutzer sind registriert?"`, `"Wer ist registriert?"`, `"Zeige registrierte Sprecher"` -> dispatches `aiona.speaker.list` (`{"language":"de"}`).
   - *(Listing works cleanly even if a multi-turn registration is awaiting a name without treating the list query as a speaker name.)*

4. **Test via HTTP without a microphone**:

```bash
# Single-turn voice transcript simulation (German & English registration)
curl -s -X POST http://127.0.0.1:8765/api/stt/transcript \
  -H "Content-Type: application/json" \
  -d '{"text":"Registriere mich als Anna","language":"de"}'

# Two-turn voice simulation (English)
curl -s -X POST http://127.0.0.1:8765/api/stt/transcript \
  -H "Content-Type: application/json" \
  -d '{"text":"Please register a speaker","language":"en"}'
curl -s -X POST http://127.0.0.1:8765/api/stt/transcript \
  -H "Content-Type: application/json" \
  -d '{"text":"My name is John","language":"en"}'

# Simulate voice listing (en & de)
curl -s -X POST http://127.0.0.1:8765/api/stt/transcript \
  -H "Content-Type: application/json" \
  -d '{"text":"Who is registered?","language":"en"}'
curl -s -X POST http://127.0.0.1:8765/api/stt/transcript \
  -H "Content-Type: application/json" \
  -d '{"text":"Welche Sprecher sind registriert?","language":"de"}'

# Direct HTTP listing via aiona.speaker.list
curl -s "http://127.0.0.1:8765/api/speaker/list?language=en"
curl -s "http://127.0.0.1:8765/api/speaker/list?language=de"

# End-to-end STT -> Available Ollama AI (with context) -> TTS test
curl -s -X POST http://127.0.0.1:8765/api/wakeword -H "Content-Type: application/json" -d '{"phrase":"aiona","score":0.95}'
curl -s -X POST http://127.0.0.1:8765/api/stt/transcript \
  -H "Content-Type: application/json" \
  -d '{"text":"Hallo Aiona, welche Sprecher kennst du und wie spät ist es?","language":"de"}'
```

### Using OpenAI (STT)

OpenAI Audio Transcriptions (`/v1/audio/transcriptions`) is supported by both [OpenAiSttWorker](src/Aiona.Workers/Runtime/OpenAiSttWorker.cs) in `Aiona.Host` and [OpenAiSttEngine](services/ui/stt.py) in the Python testing UI / wakeword worker.

- **Supported STT models** (also cataloged in [config/ai_registry.json](config/ai_registry.json)):
  - `gpt-transcribe`
  - `gpt-4o-transcribe`
  - `gpt-4o-mini-transcribe`
  - `whisper-1` (uses `verbose_json` to return detected `language` and `duration`)
  - Aliases with `openai:<model>` or `openai/<model>` (for example `openai:gpt-transcribe`) are normalized automatically.

1. **Set runtime credentials (never store secrets or URLs in `config/*.json`)**:

```bash
export OPENAI_API_KEY="sk-..."
# Optional: override the default https://api.openai.com/v1 endpoint (e.g. proxy or gateway)
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

2. **Enable cloud STT in `Aiona.Host` (`config/aiona.json`)**:

Cloud STT is gated by `BrainOptions.AllowCloudFallback` (defaults to `false`). Create or update `config/aiona.json` with:

```json
{
  "allowCloudFallback": true,
  "sttModel": "gpt-transcribe",
  "stt_language_candidates": "de,en"
}
```

If `sttModel` is set to an OpenAI model while `allowCloudFallback` is `false`, `Aiona.Host` logs a warning, falls back to local `whisper-base` for the Python wakeword worker, and rejects `POST /api/stt/transcribe` with HTTP `403`.

3. **Test OpenAI STT via `Aiona.Host` (`POST /api/stt/transcribe`)**:

```bash
# Transcribe a 16-bit PCM WAV file (multipart upload)
curl -s -X POST "http://127.0.0.1:8765/api/stt/transcribe?language=de" \
  -F "file=@path/to/utterance.wav"

# Or raw WAV body and submit the resulting transcript to Brain + Audio Archive
curl -s -X POST "http://127.0.0.1:8765/api/stt/transcribe?language=de&submit=true" \
  -H "Content-Type: audio/wav" \
  --data-binary "@path/to/utterance.wav"
```

4. **Use OpenAI STT in the Python UI or wakeword worker**:

- In [config/ui.json](config/ui.json), set `"stt": { "model": "gpt-transcribe", ... }`, or select the model via `--stt-model gpt-transcribe` when invoking [services/wakeword/worker.py](services/wakeword/worker.py) / [services/wakeword/test_model.py](services/wakeword/test_model.py).

### Using Google Gemini (STT)

Google Gemini Audio Transcription is supported in `Aiona.Host` via the official `Google.GenAI` C# SDK ([GeminiSttWorker](src/Aiona.Workers/Runtime/GeminiSttWorker.cs)) and in Python via [GeminiSttEngine](services/ui/stt.py).

- **Supported STT models** (also cataloged in [config/ai_registry.json](config/ai_registry.json)):
  - Multimodal Gemini models (`generateContent` with inline `audio/wav` + structured JSON schema): `gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-2.5-pro`, `gemini-3-flash-preview`, `gemini-3.1-pro-preview`, `gemini-3.1-flash-lite-preview`
  - Dedicated Gemini transcription models (Interactions API): `gemini-transcribe-1`, `gemini-transcribe-live-1`
  - Aliases with `google:<model>`, `gemini:<model>`, `google_gemini:<model>` (or `/` variants) are normalized automatically.

1. **Set runtime credentials (never store secrets or URLs in `config/*.json`)**:

```bash
export GEMINI_API_KEY="AIza..."
# GOOGLE_API_KEY is also accepted as a fallback environment variable
# Optional: override the default Gemini API endpoint
export GEMINI_BASE_URL="https://generativelanguage.googleapis.com"
```

2. **Enable Gemini STT in `Aiona.Host` (`config/aiona.json`)**:

```json
{
  "allowCloudFallback": true,
  "sttModel": "gemini-2.5-flash",
  "stt_language_candidates": "de,en"
}
```

When `allowCloudFallback` is `false`, `Aiona.Host` falls back to local `whisper-base` for wakeword/STT worker startup and rejects `POST /api/stt/transcribe` with HTTP `403`.

3. **Test Gemini STT via `Aiona.Host` (`POST /api/stt/transcribe`)**:

```bash
curl -s -X POST "http://127.0.0.1:8765/api/stt/transcribe?language=de" \
  -F "file=@path/to/utterance.wav"
```

4. **Use Gemini STT in the Python UI or wakeword worker**:

- In [config/ui.json](config/ui.json), set `"stt": { "model": "gemini-2.5-flash", ... }`, or pass `--stt-model gemini-2.5-flash` to [services/wakeword/worker.py](services/wakeword/worker.py) / [services/wakeword/test_model.py](services/wakeword/test_model.py).

---

## Versioning & Releases

All `.NET` libraries (`Aiona.Core`) use Semantic Versioning 2.0 via **Nerdbank.GitVersioning** configured in [version.json](version.json) and [Directory.Build.props](Directory.Build.props). Non-library executables (`Aiona.Console`) set `<IsPackable>false</IsPackable>` so only libraries are packed into `.nupkg` artifacts.

To create and push a SemVer release (`v*` tag, triggering [.github/workflows/release.yml](.github/workflows/release.yml)):

```bash
./release.sh
```

CI checks ([.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml) and [.github/workflows/codeql.yml](.github/workflows/codeql.yml)) run on pushes and pull requests to `main`.
