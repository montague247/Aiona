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

source activate_env.sh

python -m pip install --upgrade \
    openwakeword \
    onnxruntime \
    numpy \
    scipy \
    scikit-learn \
    requests \
    tqdm \
    sounddevice

source Charon/update_dev.sh Aiona
