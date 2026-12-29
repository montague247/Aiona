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

set -euo pipefail

if [ -n "${BASH_VERSION:-}" ]; then
    script_path="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
    eval 'script_path="${(%):-%x}"'
else
    script_path="$0"
fi

script_dir="$(cd -- "$(dirname -- "$script_path")" >/dev/null 2>&1 && pwd -P)"

exec "$script_dir/train_model.sh" --model aiona "$@"
