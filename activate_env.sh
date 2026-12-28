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

# Check whether this script is being sourced (supports bash and zsh)
_aiona_is_sourced() {
    if [ -n "${ZSH_VERSION:-}" ]; then
        case "${ZSH_EVAL_CONTEXT:-}" in
            *:file*) return 0 ;;
            *) return 1 ;;
        esac
    elif [ -n "${BASH_VERSION:-}" ]; then
        [ "${BASH_SOURCE[0]:-}" != "$0" ]
        return $?
    else
        return 0
    fi
}

_aiona_cleanup() {
    unset -f _aiona_is_sourced _aiona_is_compatible_python _aiona_find_python _aiona_print_status _aiona_run_step _aiona_main _aiona_cleanup 2>/dev/null || true
}

_aiona_is_compatible_python() {
    local python_bin="$1"
    "$python_bin" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] < (3, 15) else 1)' 2>/dev/null
}

_aiona_find_python() {
    local candidate=""
    local resolved=""

    for candidate in python3 python3.14 python3.13 python3.12 python3.11 python3.10; do
        resolved="$(command -v "$candidate" 2>/dev/null || true)"
        if [ -n "$resolved" ] && _aiona_is_compatible_python "$resolved"; then
            printf '%s\n' "$resolved"
            return 0
        fi
    done

    resolved="$(command -v python3 2>/dev/null || true)"
    if [ -n "$resolved" ]; then
        printf '%s\n' "$resolved"
        return 0
    fi

    return 1
}

_aiona_print_status() {
    local status_text="$1"
    local color=""

    if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
        case "$status_text" in
            OK) color='\033[0;32m' ;;
            FAILED) color='\033[0;31m' ;;
        esac
    fi

    if [ -n "$color" ]; then
        printf '[%b%s%b]\n' "$color" "$status_text" '\033[0m'
    else
        printf '[%s]\n' "$status_text"
    fi
}

_aiona_run_step() {
    local label="$1"
    shift
    local output=""
    local rc=0

    printf '%s...' "$label"
    output="$("$@" 2>&1)" || rc=$?

    if [ "$rc" -eq 0 ]; then
        _aiona_print_status "OK"
        return 0
    fi

    _aiona_print_status "FAILED"
    if [ -n "$output" ]; then
        printf '%s\n' "$output" >&2
    fi
    return "$rc"
}

_aiona_main() {
    local script_path=""
    local script_dir=""
    local venv_dir=""
    local python_bin=""

    cat <<'EOF'
   ___  _
  / _ \(_)
 / /_\ \_  ___  _ __   __ _
 |  _  | |/ _ \| '_ \ / _` |
 | | | | | (_) | | | | (_| |
 \_| |_/_|\___/|_| |_|\__,_|
 
EOF

    if [ -n "${BASH_VERSION:-}" ]; then
        script_path="${BASH_SOURCE[0]}"
    elif [ -n "${ZSH_VERSION:-}" ]; then
        # Evaluated so bash does not parse zsh-specific parameter flags
        eval 'script_path="${(%):-%x}"'
    else
        script_path="$0"
    fi

    script_dir="$(cd -- "$(dirname -- "$script_path")" >/dev/null 2>&1 && pwd -P)"
    venv_dir="${script_dir}/.venv"

    python_bin="$(_aiona_find_python)" || {
        printf 'Error: Python 3 is required to create the virtual environment.\n' >&2
        return 1
    }

    if [ -d "$venv_dir" ] && [ -x "${venv_dir}/bin/python" ]; then
        if ! _aiona_is_compatible_python "${venv_dir}/bin/python" && _aiona_is_compatible_python "$python_bin"; then
            if [ "${VIRTUAL_ENV:-}" = "$venv_dir" ] && command -v deactivate >/dev/null 2>&1; then
                deactivate
            fi
            if ! _aiona_run_step "Removing incompatible virtual environment" rm -rf "$venv_dir"; then
                return 1
            fi
        fi
    fi

    if [ "${VIRTUAL_ENV:-}" = "$venv_dir" ]; then
        if [ ! -f "${venv_dir}/pip.conf" ]; then
            if ! _aiona_run_step "Configuring default PyPI registry" sh -c '
                "${1}/bin/python" -m pip config --site set global.index-url https://pypi.org/simple &&
                "${1}/bin/python" -m pip config --site set install.index-url https://pypi.org/simple
            ' sh "$venv_dir"; then
                return 1
            fi
        fi
        printf 'Virtual environment already activated: %s\n' "${VIRTUAL_ENV}"
        return 0
    fi

    if [ ! -d "$venv_dir" ]; then
        if ! _aiona_run_step "Creating virtual environment" "$python_bin" -m venv "$venv_dir"; then
            return 1
        fi
    fi

    printf 'Activating virtual environment...'
    if [ ! -r "${venv_dir}/bin/activate" ]; then
        _aiona_print_status "FAILED"
        printf 'Missing activate script: %s/bin/activate\n' "$venv_dir" >&2
        return 1
    fi

    # shellcheck disable=SC1091
    if ! . "${venv_dir}/bin/activate"; then
        _aiona_print_status "FAILED"
        return 1
    fi
    _aiona_print_status "OK"

    if ! _aiona_run_step "Configuring default PyPI registry" sh -c '
        "${1}/bin/python" -m pip config --site set global.index-url https://pypi.org/simple &&
        "${1}/bin/python" -m pip config --site set install.index-url https://pypi.org/simple
    ' sh "$venv_dir"; then
        return 1
    fi

    if ! _aiona_run_step "Upgrading pip" "${venv_dir}/bin/python" -m pip install --upgrade pip; then
        return 1
    fi

    return 0
}

if ! _aiona_is_sourced; then
    printf 'Error: This script must be sourced: source %s\n' "${0##*/}" >&2
    _aiona_cleanup
    exit 1
fi

_aiona_main
_aiona_rc=$?
_aiona_cleanup

if [ "${_aiona_rc}" -eq 0 ]; then
    printf "Run 'deactivate' to leave the virtual environment.\n"
fi

eval "unset _aiona_rc; return ${_aiona_rc}"
