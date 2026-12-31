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
repo_root="$(cd -- "$script_dir/.." >/dev/null 2>&1 && pwd -P)"

cd "$repo_root"

# shellcheck disable=SC1091
source "$repo_root/Charon/scripts/activate_env.sh"

if [ "${AIONA_UPDATE_DEPS:-0}" = "1" ] || ! python - <<'PY' >/dev/null 2>&1
import importlib
for mod in ("openwakeword", "onnxruntime", "sherpa_onnx", "piper_tts", "huggingface_hub", "numpy", "scipy", "sounddevice", "requests", "tqdm", "PySide6", "chatterbox"):
    importlib.import_module(mod)
PY
then
    python -m pip install --upgrade \
        pip \
        setuptools \
        wheel \
        openwakeword \
        onnxruntime \
        sherpa-onnx \
        piper-tts \
        huggingface-hub \
        numpy \
        scipy \
        sounddevice \
        requests \
        tqdm \
        PySide6-Essentials \
        torchaudio \
        librosa==0.11.0 \
        s3tokenizer \
        "transformers>=5.2.0" \
        diffusers==0.29.0 \
        "resemble-perth @ git+https://github.com/resemble-ai/Perth.git@master" \
        conformer==0.3.2 \
        safetensors \
        pykakasi==2.3.0 \
        pyloudnorm \
        omegaconf \
        spacy-pkuseg
    python -m pip install --upgrade --no-deps "git+https://github.com/resemble-ai/chatterbox.git"
fi

PYTHONPATH="$repo_root/services${PYTHONPATH:+:$PYTHONPATH}" \
    python "$repo_root/services/ui/app.py" "$@"
