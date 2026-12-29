# Development Guide

## Structure

C# projects and Python services live side by side at the repository root so `.NET` (`src/`) and Python (`services/`) tooling remain cleanly isolated while sharing `config/`, `models/`, and `scripts/`:

```text
Aiona/
├── config/
│   └── wakeword_training.json   # Global, language/region, and model training config
├── src/
│   ├── Aiona.slnx               # .NET 10 solution
│   ├── Aiona.Core/              # Core .NET library
│   └── Aiona.Console/           # .NET console application
├── services/
│   └── wakeword/
│       ├── __init__.py
│       ├── __main__.py          # Entry point for `python -m wakeword`
│       ├── train_model.py       # Config-driven openWakeWord ONNX trainer
│       └── test_model.py        # Interactive / CLI wake-word microphone tester
├── models/
│   ├── wakeword/                # Pre-trained & custom .onnx wake-word models (e.g. aiona.onnx)
│   ├── piper_voices/            # Cached Piper TTS voices (downloaded on demand)
│   └── training/                # Cached RIR, ESC-50 noise, and FP validation datasets (gitignored)
├── scripts/
│   ├── train_model.sh           # Activates .venv, installs training deps, runs train_model.py
│   └── create_aiona_model.sh    # Shortcut for `./scripts/train_model.sh --model aiona`
├── lists/                       # Homebrew formula & cask snapshots
├── Charon/                      # Shared submodule (scripts/activate_env.sh, update_dev.sh)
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

Training is configured in [config/wakeword_training.json](config/wakeword_training.json) (JSON and YAML `.yaml`/`.yml` files are supported via `--config`). The configuration has three sections:

1. **`global`** — Shared defaults applied to all models:
   - Directories: `models_dir` (`models/wakeword`), `voices_dir` (`models/piper_voices`), `training_dir` (`models/training`).
   - Synthesis & augmentation: `positive_samples` (`2000`), `negative_samples` (`3000`), `augmentation_rounds` (`6`).
   - Classifier & schedule: `layer_dim` (`128`), `n_blocks` (`2`), `dropout` (`0.1`), `epochs` (`50`), `batch_size` (`128`), `lr` (`0.0003`), `max_negative_weight` (`4.0`), `target_fp_per_hour` (`0.2`), `skip_external_datasets` (`false`), `seed` (`42`).
2. **`languages`** — Reusable language and region presets (e.g., `de`, `en`, `en_US`, `en_GB`), each defining:
   - `voices`: List of voice `.onnx` paths from `rhasspy/piper-voices`.
   - `negative_phrases`: Phonetically similar words and conversational negatives for that language/region.
3. **`models`** — List of wake-word models to train. Each entry defines:
   - `name`: Identifier used for CLI selection (`--model <name>`).
   - `enabled`: Boolean (`true` by default). Disabled entries are skipped unless explicitly selected with `--model`.
   - `output`: Destination `.onnx` path (defaults to `<models_dir>/<name>.onnx`).
   - `phrase`: Target wake phrase (used to generate default `positive_variants` if omitted).
   - `languages`: Mapping of language/region codes to `{ "weight": <float>, ... }`, with optional per-model overrides for `positive_variants`, `voices`, or `negative_phrases`.
   - Any `global` key can also be overridden directly on an individual model entry.

Example adding a region-specific model alongside `aiona`:

```json
{
  "name": "aiona-en-gb",
  "enabled": true,
  "output": "models/wakeword/aiona-en-gb.onnx",
  "phrase": "aiona",
  "epochs": 40,
  "languages": {
    "en_GB": {
      "weight": 1.0
    }
  }
}
```

---

## Training Models

Run the wrapper script to activate `.venv`, install/upgrade training dependencies (`piper-tts`, `torch`, `onnx`, `onnxscript`, `huggingface-hub`, `pyyaml`, etc.), and execute [services/wakeword/train_model.py](services/wakeword/train_model.py):

```bash
# Train all enabled models in config/wakeword_training.json
./scripts/train_model.sh

# Shortcut to train only the 'aiona' model
./scripts/create_aiona_model.sh
```

During training, `train_model.py`:
- Synthesizes positive and adversarial negative clips across the configured language/region weights using Piper TTS.
- Augments clips with MIT environmental room impulse responses (`davidscripka/MIT_environmental_impulse_responses`), ESC-50 background noise, pitch/tempo perturbation, and microphone bandpass filtering.
- Incorporates real speech and music negatives (`validation_set_features.npy` from `davidscripka/openwakeword_features`), reserving 30% for false-positives-per-hour (`val_fp_hr`) validation.
- Runs 3-stage training with hard-example mining, dynamic negative-weight escalation, and top-checkpoint averaging, then exports and verifies the resulting `.onnx` model.

### Common Training Options

```bash
# List all models defined in the config file
.venv/bin/python services/wakeword/train_model.py --list-models

# Train a specific model from a custom config
./scripts/train_model.sh --config path/to/config.json --model aiona-en-gb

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
