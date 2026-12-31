#!/usr/bin/env bash
# Shared settings for the RTX 4080 Laptop GPU launchers. Source from a launcher.

absolute_path() {
    python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$1"
}

WORK="$(absolute_path "${STRATA_RTX4080M_WORK:-${XDG_DATA_HOME:-$HOME/.local/share}/strata/rtx4080m}")"
SRC="$(cd -- "$HERE/.." && pwd -P)"
STRATA="${STRATA_BIN:-$(command -v strata || true)}"
STRATA="${STRATA:-$HOME/.local/bin/strata}"
PORT="${STRATA_RTX4080M_PORT:-8080}"
HOST="${STRATA_RTX4080M_HOST:-127.0.0.1}"
CLOCK_MARK="$WORK/.gpu-clocks-locked"

valid_port() {
    [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] && (( $1 <= 65535 ))
}

read_api_key() {
    local key_file="${STRATA_RTX4080M_API_KEY_FILE:-$WORK/api-key}"
    if [[ -z "${STRATA_API_KEY:-}" && -s "$key_file" ]]; then
        STRATA_API_KEY="$(<"$key_file")"
    fi
    if [[ -z "${STRATA_API_KEY:-}" || ! "$STRATA_API_KEY" =~ [^[:space:]] ]]; then
        unset STRATA_API_KEY
    else
        export STRATA_API_KEY
    fi
}

locate_terminal() {
    [[ -x "$STRATA" ]] || { echo "[ERROR] Strata executable not found: $STRATA (set STRATA_BIN)" >&2; exit 1; }
    STRATA="$(absolute_path "$STRATA")"
    TERMINAL="$(dirname "$(dirname "$STRATA")")"
    PY="${STRATA_RTX4080M_PYTHON:-$TERMINAL/python/bin/python3.12}"
    if [[ ! -x "$PY" && -z "${STRATA_RTX4080M_PYTHON:-}" ]]; then
        PY=python3
    fi
    [[ -d "$TERMINAL/strata_control" ]] || {
        echo "[ERROR] STRATA_BIN must point to bin/strata in a Terminal installation or checkout" >&2
        exit 1
    }
}

running_profile() {
    local dir="${STRATA_PROFILE_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/strata/profiles}" f name
    for f in "$dir"/rtx4080m-*.json; do
        [[ -f "$f" ]] || continue
        name="$(basename "$f" .json)"
        if "$STRATA" runtime status --profile "$name" --output json 2>/dev/null | python3 -c '
import json, sys
d = json.loads(sys.stdin.read() or "{}")
sys.exit(0 if d.get("state") not in (None, "stopped") and str(d.get("api_url", "")).endswith(":" + sys.argv[1]) else 1)
' "$PORT"; then
            echo "$name"
            return
        fi
    done
    echo "-"
}

lock_clocks() {
    if [[ "${STRATA_LOCK_CLOCKS:-0}" == 1 ]]; then
        if sudo -n nvidia-smi -lgc 2100,3105 >/dev/null 2>&1; then
            touch "$CLOCK_MARK"
            echo "[rtx4080m] GPU clock floor pinned at 2100 MHz (--stop gives the clocks back)"
        else
            echo "[rtx4080m] could not pin the GPU clocks (requires sudo access to nvidia-smi)" >&2
        fi
    fi
}

unlock_clocks() {
    if [[ -e "$CLOCK_MARK" ]]; then
        if sudo -n nvidia-smi -rgc >/dev/null 2>&1; then
            rm -f -- "$CLOCK_MARK"
            echo "[rtx4080m] GPU clocks back to the driver default"
        else
            echo "[rtx4080m] could not reset the GPU clocks (sudo nvidia-smi -rgc does it)" >&2
        fi
    fi
}

checked_combined_cache() {
    local path="${STRATA_RTX4080M_COMBINED_CACHE:-off}"
    local mount="${STRATA_CACHE_DISK_MOUNT:-}"
    # The supervisor passes open descriptors for the verified mount and
    # the locked vision folder. Refuse an unchecked path.
    if [[ "$path" != off && -n "$mount" && "$path" == "$mount/"* &&
          "/proc/self/fd/9" -ef "$mount" &&
          "/proc/self/fd/8" -ef "$path/vision" ]]; then
        echo "$path"
    else
        echo off
    fi
}
