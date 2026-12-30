#!/usr/bin/env bash
#   ___  _
#  / _ \(_)
# / /_\ \_  ___  _ __   __ _
# |  _  | |/ _ \| '_ \ / _` |
# | | | | | (_) | | | | (_| |
# \_| |_/_|\___/|_| |_|\__,_|
#
# Copyright (c) Dirk Helbig. All rights reserved.
#

# Stop script on NZEC
set -e
# Stop script if unbound variable found (use ${var:-} if intentional)
set -u
# By default cmd1 | cmd2 returns exit code of cmd2 regardless of cmd1 success
# This is causing it to fail
set -o pipefail

if [ -n "${BASH_VERSION:-}" ]; then
    script_path="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
    # Evaluated so bash does not parse zsh-specific parameter flags
    eval 'script_path="${(%):-%x}"'
else
    script_path="$0"
fi

script_dir="$(cd -- "$(dirname -- "$script_path")" >/dev/null 2>&1 && pwd -P)"
cd "$script_dir"

source "$script_dir/Charon/scripts/activate_env.sh"

python -m pip install --upgrade \
    pip \
    setuptools \
    wheel \
    openwakeword \
    onnxruntime \
    numpy \
    scipy \
    scikit-learn \
    requests \
    tqdm \
    sounddevice \
    sherpa-onnx \
    piper-tts \
    huggingface-hub \
    PySide6-Essentials

"$script_dir/Charon/update_dev.sh" Aiona

python - <<'PY'
from importlib.metadata import version
import platform
import numpy
import sounddevice
import onnxruntime
import openwakeword
import sherpa_onnx
import PySide6

print(f"Python version: {platform.python_version()}")
print(f"Architecture: {platform.machine()}")
print(f"NumPy version: {numpy.__version__}")
print(f"Sounddevice version: {sounddevice.__version__}")
print(f"ONNX Runtime version: {onnxruntime.__version__}")
print(f"OpenWakeWord version: {version('openwakeword')}")
print(f"Sherpa-ONNX version: {sherpa_onnx.__version__}")
print(f"Piper-TTS version: {version('piper-tts')}")
print(f"PySide6 version: {PySide6.__version__}")
PY
