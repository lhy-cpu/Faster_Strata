#!/usr/bin/env bash
# Run the two RTX 4080 Laptop GPU profiles on one address through llama-swap.
set -Eeuo pipefail

usage() {
    cat <<'HELP'
Usage: start-combine-rtx4080m.sh [--plan|--status|--stop]

Set LLAMA_SWAP_BIN for llama-swap if it is outside PATH. A shared inference
key is read from STRATA_API_KEY or STRATA_RTX4080M_API_KEY_FILE.
Set STRATA_DEFAULT_MODEL=qwen4|gyro (default: qwen4).
Set STRATA_RTX4080M_PORT and STRATA_BACKEND_PORT to override 8080 and 18080.
Set STRATA_RTX4080M_CACHE_MOUNT to a writable, dedicated Linux mount to
enable the persistent conversation and vision caches. STRATA_RTX4080M_CACHE_DIR
may select an immediate subdirectory (default: <mount>/strata).
STRATA_RTX4080M_CACHE_UUID pins the expected filesystem.
STRATA_RTX4080M_CACHE_MIB (204800) and STRATA_RTX4080M_CACHE_MIN_FREE_MIB
(16384) set the SSD conversation cache budget and minimum disk space reserve.
Missing or invalid mounts disable these caches.
HELP
}
MODE=start
[[ "$#" -le 1 || "${1:-}" == --serve-model ]] || { usage >&2; exit 2; }
case "${1:-}" in
    "") ;;
    -h|--help) usage; exit 0 ;;
    --plan) MODE=plan ;;
    --status) MODE=status ;;
    --stop) MODE=stop ;;
    --serve-model) MODE=serve ;;
    *) usage >&2; exit 2 ;;
esac

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/launch-common.sh"
SWAP_BIN="${LLAMA_SWAP_BIN:-$(command -v llama-swap || true)}"
SWAP_DIR="$WORK/llama-swap"
CONF="$SWAP_DIR/config.yaml"
PIDF="$SWAP_DIR/llama-swap.pid"
LOG="$WORK/logs/llama-swap.log"
LISTEN="127.0.0.1:$PORT"
BACKEND_PORT="${STRATA_BACKEND_PORT:-18080}"
QWEN4_ID="${STRATA_RTX4080M_QWEN4_MODEL_ID:-qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-iq4-xs}"
GYRO_ID="${STRATA_RTX4080M_GYRO_MODEL_ID:-qwen3.8-flash-next-gyro-gyro-s}"
QWEN4_SH="$HERE/start-qwen4-abliterated-UD-IQ4_XS-rtx4080m.sh"
GYRO_SH="$HERE/start-qwen38-gyro-s-abliterated-TQ1_0-rtx4080m.sh"
COMBINE_SH="$HERE/start-combine-rtx4080m.sh"
CACHE_MOUNT="${STRATA_RTX4080M_CACHE_MOUNT:-}"
CACHE_UUID="${STRATA_RTX4080M_CACHE_UUID:-}"
CACHE_DIR="${STRATA_RTX4080M_CACHE_DIR:-${CACHE_MOUNT:+$CACHE_MOUNT/strata}}"

valid_port "$PORT" && valid_port "$BACKEND_PORT" && [[ "$PORT" != "$BACKEND_PORT" ]] || {
    echo "[ERROR] proxy and backend need distinct TCP ports" >&2
    exit 2
}
for id in "$QWEN4_ID" "$GYRO_ID"; do
    [[ "$id" =~ ^[a-zA-Z0-9._-]+$ ]] || { echo "[ERROR] invalid model ID: $id" >&2; exit 2; }
done
[[ "$QWEN4_ID" != "$GYRO_ID" ]] || { echo "[ERROR] model IDs must be distinct" >&2; exit 2; }

prepare_ssd_cache() {
    local uuid options device path relative
    # Pin and verify the mount before any filesystem mutation.
    [[ "$CACHE_MOUNT" == /* && "$CACHE_DIR" == "$CACHE_MOUNT/"* ]] || return 1
    [[ "$CACHE_MOUNT" == "$(absolute_path "$CACHE_MOUNT")" ]] || return 1
    [[ "$CACHE_DIR" != *[[:space:]=]* && "$CACHE_DIR" == "$(absolute_path "$CACHE_DIR")" ]] || return 1
    [[ "${STRATA_RTX4080M_CACHE_MIB:-204800}" =~ ^[1-9][0-9]*$ &&
       "${STRATA_RTX4080M_CACHE_MIN_FREE_MIB:-16384}" =~ ^(0|[1-9][0-9]*)$ ]] || return 1
    [[ -d "$CACHE_MOUNT" ]] || return 1
    relative="${CACHE_DIR#"$CACHE_MOUNT/"}"
    [[ "$relative" =~ ^[a-zA-Z0-9._-]+$ ]] || return 1
    exec 9<"$CACHE_MOUNT" || return 1
    cd -P /proc/self/fd/9 || return 1
    options="$(findmnt --first-only --noheadings --mountpoint "$CACHE_MOUNT" --output OPTIONS)" || return 1
    uuid="$(findmnt --first-only --noheadings --mountpoint "$CACHE_MOUNT" --output UUID)" || return 1
    [[ ( -z "$CACHE_UUID" || "$uuid" == "$CACHE_UUID" ) && ",$options," == *,rw,* && -w . ]] || return 1
    device="$(stat -c %d .)" || return 1
    [[ "$device" == "$(stat -c %d "$CACHE_MOUNT")" && "$device" != "$(stat -c %d /)" ]] || return 1
    for path in "$relative" "$relative/vision" "$relative/conversation-kv"; do
        [[ ! -L "$path" ]] || return 1
        [[ -d "$path" ]] || mkdir -m 700 -- "$path" || return 1
        [[ "$device" == "$(stat -c %d "$path")" && -w "$path" && -x "$path" ]] || return 1
    done
    # Preserve the lock while the active server owns its vision cache.
    exec 8<"$relative/vision" || return 1
    flock -n 8 || return 1
    export STRATA_CACHE_DISK_MOUNT="$CACHE_MOUNT" STRATA_CACHE_DISK_UUID="$uuid"
}

# llama-swap enters here on each model load and switch.
if [[ "$MODE" == serve ]]; then
    [[ "$#" -eq 3 ]] && valid_port "$3" || exit 2
    case "$2" in
        qwen4) model_sh="$QWEN4_SH" ;;
        gyro) model_sh="$GYRO_SH" ;;
        *) exit 2 ;;
    esac
    export STRATA_RTX4080M_COMBINED_CACHE=off
    if [[ -n "$CACHE_MOUNT" ]]; then
        save_pwd="$PWD"
        if prepare_ssd_cache; then
            STRATA_RTX4080M_COMBINED_CACHE="$CACHE_DIR"
            echo "[combine] $2: vision and persistent conversation cache on $CACHE_MOUNT" >&2
        else
            exec 8<&- 9<&-
            echo "[combine] $2: disk cache unavailable at $CACHE_MOUNT" >&2
            if [[ -n "${STRATA_VISION_CACHE_DIR:-}" &&
                  "$(absolute_path "$STRATA_VISION_CACHE_DIR")" == "$(absolute_path "$CACHE_MOUNT")/"* ]]; then
                unset STRATA_VISION_CACHE_DIR
            fi
        fi
        cd "$save_pwd"
    fi
    exec "$model_sh" --serve-port "$3"
fi

case "${STRATA_DEFAULT_MODEL:-qwen4}" in
    qwen4) DEFAULT_ID="$QWEN4_ID" ;;
    gyro) DEFAULT_ID="$GYRO_ID" ;;
    *) echo "[ERROR] STRATA_DEFAULT_MODEL must be qwen4 or gyro" >&2; exit 2 ;;
esac
if [[ "$MODE" == plan ]]; then
    printf 'llama-swap: http://%s\nStrata backend: http://127.0.0.1:%s\n' "$LISTEN" "$BACKEND_PORT"
    printf 'Default model: %s\nWork directory: %s\n' "$DEFAULT_ID" "$WORK"
    if [[ -n "$CACHE_MOUNT" ]]; then
        printf 'Persistent cache requested at %s\n' "$CACHE_DIR"
    else
        printf 'Persistent cache: disabled\n'
    fi
    exit 0
fi

read_api_key

swap_pid() {
    local pid
    [[ -s "$PIDF" ]] || return 1
    pid="$(<"$PIDF")"
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 1
    [[ -r "/proc/$pid/cmdline" ]] && tr '\0' '\n' <"/proc/$pid/cmdline" | grep -Fx -- "$CONF" >/dev/null && { echo "$pid"; return 0; }
    return 1
}

authenticated_curl() {
    curl -s --max-time 5 -H @- "$@" <<<"Authorization: Bearer ${STRATA_API_KEY:-}"
}
http_code() { authenticated_curl -o /dev/null -w '%{http_code}' "$1" || true; }

listener_active() { [[ -n "$(ss -ltnH "sport = :$1")" ]]; }

status() {
    local pid
    if ! pid="$(swap_pid)"; then
        echo "llama-swap: not running"
        return 1
    fi
    echo "llama-swap: running (pid $pid) on http://$LISTEN, log $LOG"
    { authenticated_curl "http://$LISTEN/running" || true; } | python3 -c '
import json, sys
try:
    running = json.load(sys.stdin).get("running") or []
except ValueError:
    running = []
names = [str(m.get("model")) + " (" + str(m.get("state")) + ")" for m in running]
print("loaded model: " + (", ".join(names) or "none"))
'
    if [[ "$(http_code "http://127.0.0.1:$BACKEND_PORT/health")" == 200 ]]; then
        echo "Strata server: http://127.0.0.1:$BACKEND_PORT (web page and Monitor)"
    else
        echo "Strata server: not answering on 127.0.0.1:$BACKEND_PORT (no model loaded, or one is loading)"
    fi
}

if [[ "$MODE" == status ]]; then
    status || true
    exit 0
fi

if [[ "$MODE" == stop ]]; then
    if pid="$(swap_pid)"; then
        echo "[combine] stopping llama-swap (pid $pid) and the loaded model ..."
        kill -TERM "$pid"
        for _ in $(seq 1 90); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -0 "$pid" 2>/dev/null && { echo "[combine] llama-swap did not stop in 90 s: killed" >&2; kill -KILL "$pid"; }
    else
        echo "llama-swap is not running."
    fi
    rm -f "$PIDF"
    unlock_clocks
    exit 0
fi

# ---- start
if swap_pid >/dev/null; then
    status
    exit 0
fi
[[ "${STRATA_API_KEY:-}" =~ ^[a-zA-Z0-9._~+/=-]+$ && "$STRATA_API_KEY" != [Nn][Oo][Nn][Ee] ]] || {
    echo "[ERROR] set STRATA_API_KEY or provide a file with one bearer token" >&2
    exit 2
}
[[ -x "$SWAP_BIN" ]] || { echo "[ERROR] llama-swap not found (set LLAMA_SWAP_BIN)" >&2; exit 1; }
locate_terminal
for f in "$QWEN4_SH" "$GYRO_SH"; do
    [[ -x "$f" ]] || { echo "[ERROR] launcher missing: $f" >&2; exit 1; }
done
current="$(running_profile)"
if [[ "$current" != "-" ]]; then
    echo "[combine] stopping the single-model runtime on port $PORT ($current)"
    "$STRATA" runtime stop --profile "$current" --wait 180
fi
command -v ss >/dev/null || { echo "[ERROR] ss is required (usually provided by iproute2)" >&2; exit 1; }
for port in "$PORT" "$BACKEND_PORT"; do
    if listener_active "$port"; then
        echo "[ERROR] port $port is in use; stop that service first" >&2
        exit 1
    fi
done

umask 077
mkdir -p "$SWAP_DIR" "$(dirname "$LOG")"

yaml_command() {
    python3 -c 'import json, shlex, sys; print(json.dumps(shlex.join(sys.argv[1:])))' "$COMBINE_SH" --serve-model "$1" "$BACKEND_PORT"
}
cat >"$CONF.tmp" <<EOF
# written by start-combine-rtx4080m.sh at every start; edit the script, not this file
healthCheckTimeout: 500
logLevel: info
globalTTL: 0
unloadTimeout: 60
sendLoadingState: false
apiKeys:
  - "\${env.STRATA_API_KEY}"
upstream:
  # the Strata web page polls these: looking at a model's page through /upstream/<model>/ must not load that model
  ignorePaths:
    - '.*\\.(js|json|css|png|gif|jpg|jpeg|ico|txt|svg|woff|woff2)$'
    - '^/$'
    - '^/(health|metrics|metrics/prometheus|config|settings|mcp|api-monitor|v1/status|api/requests|api/expert-heat)$'
models:
  "$QWEN4_ID":
    name: "Qwen4-35B-A3B abliterated UD-IQ4_XS (RTX4080M)"
    cmd: $(yaml_command qwen4)
    proxy: http://127.0.0.1:$BACKEND_PORT
    checkEndpoint: /health
    ttl: 0
  "$GYRO_ID":
    name: "Qwen3.8-Flash-Next Gyro-S abliterated TQ1_0 (RTX4080M)"
    cmd: $(yaml_command gyro)
    proxy: http://127.0.0.1:$BACKEND_PORT
    checkEndpoint: /health
    ttl: 0
hooks:
  on_startup:
    preload:
      - "$DEFAULT_ID"
EOF
mv "$CONF.tmp" "$CONF"
"$SWAP_BIN" -config "$CONF" -validate >/dev/null || { echo "[ERROR] llama-swap rejected $CONF" >&2; exit 1; }

lock_clocks

# the model scripts read their own settings: none of the single-model overrides of this shell leak into them
echo "[combine] starting llama-swap on http://$LISTEN, loading $DEFAULT_ID ..."
env -u STRATA_CONTEXT -u STRATA_DRAFT -u STRATA_KV -u STRATA_CONV_CACHE \
    setsid nohup "$SWAP_BIN" -config "$CONF" -listen "$LISTEN" >>"$LOG" 2>&1 </dev/null &
echo $! >"$PIDF"

for _ in $(seq 1 30); do [[ "$(http_code "http://$LISTEN/health")" == 200 ]] && break; sleep 1; done
[[ "$(http_code "http://$LISTEN/health")" == 200 ]] || { echo "[ERROR] llama-swap did not come up (log: $LOG)" >&2; exit 1; }
t0=$SECONDS
until [[ "$(http_code "http://127.0.0.1:$BACKEND_PORT/health")" == 200 ]]; do
    swap_pid >/dev/null || { echo "[ERROR] llama-swap exited (log: $LOG)" >&2; exit 1; }
    (( SECONDS - t0 < 500 )) || { echo "[ERROR] $DEFAULT_ID did not load in 500 s (log: $LOG)" >&2; exit 1; }
    sleep 2
done
echo "[combine] $DEFAULT_ID loaded in $((SECONDS - t0)) s"
status
