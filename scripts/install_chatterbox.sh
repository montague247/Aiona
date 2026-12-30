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
venv_dir="${AIONA_CHATTERBOX_VENV:-$repo_root/.venv_chatterbox}"

# Chatterbox pins torch==2.6.0 for Python <3.14, so select Python 3.10-3.13.
_find_chatterbox_python() {
    local candidate=""
    local resolved=""
    for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
        resolved="$(command -v "$candidate" 2>/dev/null || true)"
        if [ -n "$resolved" ] && "$resolved" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)' 2>/dev/null; then
            printf '%s\n' "$resolved"
            return 0
        fi
    done
    return 1
}

python_bin="$(_find_chatterbox_python)" || {
    printf 'Error: Python >=3.10,<3.14 is required for Chatterbox Multilingual V3 (torch==2.6.0).\n' >&2
    exit 1
}

if [ ! -x "$venv_dir/bin/python" ]; then
    printf 'Creating isolated Chatterbox virtual environment at %s (%s)...\n' "$venv_dir" "$python_bin"
    "$python_bin" -m venv "$venv_dir"
    "$venv_dir/bin/python" -m pip config --site set global.index-url https://pypi.org/simple
    "$venv_dir/bin/python" -m pip config --site set install.index-url https://pypi.org/simple
fi

if [ "${AIONA_UPDATE_DEPS:-0}" = "1" ] || ! "$venv_dir/bin/python" -c "from chatterbox.mtl_tts import ChatterboxMultilingualTTS; import inspect; assert 't3_model' in inspect.signature(ChatterboxMultilingualTTS.from_pretrained).parameters" >/dev/null 2>&1; then
    "$venv_dir/bin/python" -m pip install --upgrade pip setuptools wheel
    # Install Resemble AI Chatterbox master (includes multilingual v3 checkpoint support)
    "$venv_dir/bin/python" -m pip install --upgrade "git+https://github.com/resemble-ai/chatterbox.git"
fi

"$venv_dir/bin/python" - <<'PY'
import torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS, MULTILINGUAL_T3_MODELS

print(f"Chatterbox ready | torch={torch.__version__} | mps={torch.backends.mps.is_available()} | t3_models={list(MULTILINGUAL_T3_MODELS)}")
PY
