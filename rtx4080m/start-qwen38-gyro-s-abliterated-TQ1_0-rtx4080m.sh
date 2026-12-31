#!/usr/bin/env bash
# Qwen3.8-Flash-Next Gyro-S abliterated TQ1_0 on the RTX4080M-32G fork engine (RTX 4080 Laptop GPU 12 GB, i9-13900HX, 32 GB RAM).
#
#   ./start-qwen38-gyro-s-abliterated-TQ1_0-rtx4080m.sh            start (or report) the server on port 8080
#   ./start-qwen38-gyro-s-abliterated-TQ1_0-rtx4080m.sh --plan     show what would start, start nothing
#   ./start-qwen38-gyro-s-abliterated-TQ1_0-rtx4080m.sh --stop     stop it
#   ./start-qwen38-gyro-s-abliterated-TQ1_0-rtx4080m.sh --serve-port N   run the server in the foreground on port N (for start-combine-rtx4080m.sh's llama-swap)
#
#   STRATA_CONTEXT=256k (default) | 128k | 64k | 512k ...   the context window
#   STRATA_KV=stream (default) | grow | vram               where the K/V lives: stream = 32K cells per layer in VRAM, the whole K/V in pinned RAM
#                                                          (3.1 GiB at 256K), ~4900 expert slots at any depth; grow = in VRAM only for the cells the
#                                                          requests reach (as fast on short prompts, but a ~240K-token prompt finds no VRAM left and
#                                                          is refused); vram = the whole K/V in VRAM (what `strata launch` writes at 256K, ~2100 slots)
#   STRATA_DRAFT=dflash2 (default) | mtp | off             the drafter (MTP: level overall, a little faster on Chinese prose, slower on code)
#   STRATA_CONV_CACHE=off (default) | auto | N             RAM for parked conversations: off = none (one client, one session: its next turn still
#                                                          continues the live session; any other request in between - a new session, a title
#                                                          request - makes the next turn read its whole prompt again); auto = the engine's own
#                                                          size (up to 8192 MiB, 4 of them; a conversation is parked only when another request
#                                                          takes the session: ~2.1 GiB at 98K tokens, ~4 GiB at 240K, restored in 0.1-2 s);
#                                                          N = at most N MiB, one conversation (one larger than N is not parked at all)
#   STRATA_LOCK_CLOCKS=0 (default) | 1                      pin the GPU clock floor first (needs passwordless sudo for nvidia-smi); --stop resets it
#
# What differs from start-abliterated.sh (stock 0.1.73 engine, `strata launch`): the engine (this fork, flash_next shape, sm_89 build, with the 2 MiB
# pinned pages that read the PCIe link at 23.9 GB/s instead of 12.8), the K/V streamed to RAM and STRATA_L3_PF=0 (rtx4080m/README-gyro.md has the
# numbers).  The model file, the pack and
# the data folder are the stock install's and are not written to.  Everything this script makes lives in $WORK.
set -Eeuo pipefail

usage() {
    printf 'Usage: %s [--plan|--stop|--serve-port PORT]\n' "$0"
    echo "Set STRATA_BIN for the Terminal and STRATA_RTX4080M_GYRO_PROFILE for the prepared base profile."
    echo "Set STRATA_RTX4080M_GYRO_ENGINE for the matching CUDA engine."
}
MODE=start
case "${1:-}" in
    "") ;;
    -h|--help) usage; exit 0 ;;
    --plan) MODE=plan ;;
    --stop) MODE=stop ;;
    --serve-port) MODE=serve; SERVE_PORT="${2:-}"; shift ;;
    *) usage >&2; exit 2 ;;
esac
[[ "$#" -le 1 ]] || { usage >&2; exit 2; }

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$HERE/launch-common.sh"
if [[ "$MODE" == serve ]]; then
    PORT="$SERVE_PORT"
    HOST=127.0.0.1
fi
valid_port "$PORT" || { echo "[ERROR] invalid port: $PORT" >&2; exit 2; }

locate_terminal
if [[ "$MODE" == stop ]]; then
    current="$(running_profile)"
    rc=0
    if [[ "$current" == "-" ]]; then
        echo "No RTX 4080 Laptop GPU profile is serving on port $PORT."
    else
        "$STRATA" runtime stop --profile "$current" --wait 180 || rc=$?
    fi
    unlock_clocks
    exit "$rc"
fi

ENGINE="$(absolute_path "${STRATA_RTX4080M_GYRO_ENGINE:-$WORK/engine/strata-gyro}")"
[[ -x "$ENGINE" ]] || { echo "[ERROR] CUDA engine not found: $ENGINE (see $HERE/README-gyro.md)" >&2; exit 1; }
BASE_PROFILE="${STRATA_RTX4080M_GYRO_PROFILE:-launch-gyro-s-256k}"
read_api_key
if [[ "$HOST" != 127.0.0.1 && "$HOST" != ::1 && "$HOST" != localhost &&
      ( -z "${STRATA_API_KEY:-}" || "${STRATA_API_KEY:-}" == [Nn][Oo][Nn][Ee] ) ]]; then
    echo "[ERROR] Set STRATA_API_KEY for a non-loopback bind address" >&2
    exit 2
fi
if [[ "$MODE" == plan ]]; then
    export PYTHONDONTWRITEBYTECODE=1
else
    umask 077
fi

export STRATA_CONTEXT="${STRATA_CONTEXT:-256k}"
KV="${STRATA_KV:-stream}"
case "$KV" in grow|stream|vram) ;; *) echo "[ERROR] STRATA_KV must be grow, stream or vram" >&2; exit 2 ;; esac
DRAFT="${STRATA_DRAFT:-dflash2}"
case "$DRAFT" in mtp|dflash2|off) ;; *) echo "[ERROR] STRATA_DRAFT must be dflash2, mtp or off" >&2; exit 2 ;; esac
CONV="${STRATA_CONV_CACHE:-off}"
[[ "$CONV" == auto || "$CONV" == off || "$CONV" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] STRATA_CONV_CACHE must be auto, off or a number of MiB" >&2; exit 2; }
COMBINED_CACHE=
if [[ "$MODE" == serve ]]; then
    COMBINED_CACHE="$(checked_combined_cache)"
fi

PROFILE="$(
    cd "$TERMINAL"
    "$PY" - "$STRATA" "$BASE_PROFILE" "$WORK" "$ENGINE" "$KV" "$DRAFT" "$CONV" "$MODE" "$COMBINED_CACHE" "$HOST" "$PORT" <<'PYCODE'
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from strata_cli.launch.catalog import Catalog
from strata_cli.launch.settings import parse_context
from strata_control import drafting, profiles

strata, base_name, work, engine, kv_mode, draft, conv, mode, cache_dir, host, port = sys.argv[1:]
try:
    context = parse_context(os.environ["STRATA_CONTEXT"])
except (ValueError, OverflowError) as error:
    raise SystemExit(str(error)) from None
if mode == "plan":
    with tempfile.TemporaryDirectory() as plan_root:
        sizes = Catalog(root=plan_root).contexts_for("gyro", "gyro-s")
else:
    sizes = Catalog().contexts_for("gyro", "gyro-s")
if context > max(sizes):
    raise SystemExit(f"Requested {context} tokens. Gyro-S takes up to {max(sizes)}.")

base, _ = profiles.load(base_name)
config = profiles.read_run_config(Path(base["source_config"]))


def without(args, flag, value=True):
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if value else 1
            continue
        out.append(args[i])
        i += 1
    return out


args = list(config["args"])
for flag in ("--max-context", "--kv-resident", "--pool-workers", "--draft", "--draft-model", "--draft-fallback", "--mtp-draft-vocab",
             "--draft-conf", "--mtp-q4", "--conversation-cache-mib", "--conversation-cache-slots"):
    args = without(args, flag)
args = without(args, "--kv-grow", value=False)
try:
    native = args.index("--native")
    pack = Path(args[args.index("--pack") + 1])
except (ValueError, IndexError):
    raise SystemExit("The base profile must use a Gyro-S native GGUF and expert pack.") from None
if override := os.environ.get("STRATA_RTX4080M_GYRO_MODEL"):
    model = str(Path(override).expanduser().resolve())
    for flag in ("--native", "--ple-gguf"):
        if flag in args:
            args[args.index(flag) + 1] = model
    if isinstance(config.get("vision"), dict):
        config["vision"]["model"] = model
for file in (Path(args[native + 1]), pack / "experts.bin", pack / "dense.bin"):
    if not file.is_file() or not file.stat().st_size:
        raise SystemExit(f"Prepare the base Gyro-S profile first. File missing or empty: {file}")
data = drafting.data_dir_of(args)
if draft == "mtp" and (not data or not (data / "mtp/rt/experts.bin").is_file()):
    raise SystemExit("Prepare the MTP drafter in the base profile, or set STRATA_DRAFT=off.")
if draft == "dflash2" and (not data or not drafting.drafter_ready(data, config.get("model_name"), config.get("backend"))):
    raise SystemExit("Prepare the DFlash2 drafter in the base profile, or set STRATA_DRAFT=off.")
args += ["--max-context", str(context)]
# 23 CPU expert workers (7 P-cores + all 16 E-cores; the engine picks 15, which leaves two of the four E-core clusters idle): the trellis
# rows read their 256 KiB state table from L2, and four E-cores sharing one cluster's L2 get 2.2x one core's throughput, not 4x, so the
# work spreads over every cluster.  Decode +8-10% (chat 53.9 -> 58.5, code 56.5 -> 61.1, zh 45.1 -> 48.9, JSON 54.1 -> 59.4 tok/s, 3 rounds)
args += ["--pool-workers", "23"]
# 256K of int8 K/V in VRAM leaves ~2100 expert slots (of 24576); streamed to pinned RAM, ~4900, and a ~240K-token prompt reads at 1740 tok/s
# instead of 566 (decode at that depth 33 instead of 28 tok/s).  The elastic K/V (grow) has the most slots on short prompts but runs out of VRAM
# before 256K
if kv_mode == "grow":
    args += ["--kv-grow"]
elif kv_mode == "stream" and context > 32768:
    args += ["--kv-resident", "32768"]
# Discard inherited spill paths. A checked mount in the supervisor is the
# only source of persistent spill settings.
for flag in ("--conversation-spill-dir", "--conversation-spill-mib", "--conversation-spill-checkpoint-tokens"):
    args = without(args, flag)
    if config.get("user_args"):
        config["user_args"] = without(config["user_args"], flag)
args = without(args, "--conversation-spill-persist", value=False)
if config.get("user_args"):
    config["user_args"] = without(config["user_args"], "--conversation-spill-persist", value=False)
if not cache_dir:
    args += ["--conversation-spill-mib", "0"]
if cache_dir:
    for flag in ("--conversation-cache-mib", "--conversation-cache-slots", "--session-min-free-mib"):
        args = without(args, flag)
        if config.get("user_args"):
            config["user_args"] = without(config["user_args"], flag)
    cache_mib = os.environ.get("STRATA_RTX4080M_CACHE_MIB", "204800")
    min_free_mib = os.environ.get("STRATA_RTX4080M_CACHE_MIN_FREE_MIB", "16384")
    args += ["--conversation-cache-mib", "0", "--conversation-spill-mib", "0" if cache_dir == "off" else cache_mib]
    if cache_dir != "off":
        args += ["--conversation-spill-dir", f"{cache_dir}/conversation-kv",
                 "--conversation-spill-persist", "--conversation-spill-checkpoint-tokens", "1024",
                 "--session-min-free-mib", min_free_mib]
        if isinstance(config.get("vision"), dict):
            config["vision"].update(cache_dir=f"{cache_dir}/vision", cache_max_images=4000)
    elif isinstance(config.get("vision"), dict) and (mount := os.environ.get("STRATA_RTX4080M_CACHE_MOUNT")):
        if vision_path := config["vision"].get("cache_dir"):
            if Path(vision_path).expanduser().resolve().is_relative_to(Path(mount).resolve()):
                config["vision"].pop("cache_dir")
elif conv == "off":
    args += ["--conversation-cache-mib", "0"]
elif conv != "auto":
    args += ["--conversation-cache-mib", conv, "--conversation-cache-slots", "1"]
tag = f"{context}-{kv_mode}-{draft}"
if cache_dir:
    tag += "-combine"
elif conv != "off":
    tag += f"-cc{conv}"

tag += f"-p{port}"
config["exe"] = engine
config["host"], config["port"] = host, int(port)
for key in ("api_key", "api_keys"):
    config.pop(key, None)
config["args"] = args
config["args_written"] = list(args)
config["drafting"] = draft                               # the launcher puts that drafter's flags on (serve/server.py, strata_control/drafting.py)
config["mtp"] = draft != "off"
# STRATA_L3_PF=0: the engine's next-layer expert prefetch (on by itself on a <= 13 GiB card) reads from the page-cache-mapped experts here and costs
# decode 20-40% (chat 41 -> 52, code 33 -> 54 tok/s); start-abliterated.sh sets it too
config["env"] = {**(config.get("env") or {}), "STRATA_L3_PF": "0"}
for key in ("args_derived", "engine_ready_s", "state_epoch"):
    config.pop(key, None)
logs = Path(work) / "logs"
config["log"] = str(logs / f"strata-gyro-s-{tag}.log")
config["display_name"] = f"Qwen3.8-Flash-Next Gyro-S abliterated (RTX4080M, KV {kv_mode}, {draft}, conversation cache {conv})"

if mode == "plan":
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as temp:
        json.dump(config, temp)
        temp.flush()
        result = subprocess.run([strata, "serve", "--profile", temp.name, "--plan"], stdout=sys.stderr)
    if result.returncode:
        raise SystemExit(result.returncode)
    print(f"RTX4080M Gyro-S preview: {context} tokens, K/V {kv_mode}, drafter {draft}, conversation cache {conv}, address {host}:{port}.", file=sys.stderr)
    print("-")
    raise SystemExit(0)

logs.mkdir(mode=0o700, parents=True, exist_ok=True)
folder = Path(work) / "launch-contexts"
folder.mkdir(mode=0o700, exist_ok=True)
path = folder / f"gyro-s-{tag}.json"
content = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
if not path.exists() or path.read_text() != content:
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as temp:
        temp.write(content)
    os.replace(temp.name, path)
target = f"rtx4080m-gyro-s-{tag}"
saved = profiles.profile_dir() / f"{target}.json"
if not saved.exists():
    try:
        profiles.create(target, str(path))
    except profiles.ProfileError:
        if not saved.is_file():
            raise
profile, _ = profiles.load(target)
if profile["source_config"] != str(path.resolve()):
    raise SystemExit(f"Profile {target} refers to another run config.")
print(target)
PYCODE
)" || exit 2
[[ "$PROFILE" == "-" ]] && exit 0

if [[ "$MODE" == serve ]]; then
    # under a supervisor (start-combine-rtx4080m.sh's llama-swap): this process becomes the server, SIGTERM stops it and its engine
    "$STRATA" profile validate "$PROFILE" >/dev/null
    exec "$STRATA" serve --profile "$PROFILE" --port "$SERVE_PORT"
fi
"$STRATA" profile validate "$PROFILE"
current="$(running_profile)"
if [[ "$current" == "$PROFILE" ]]; then
    exec "$STRATA" runtime status --profile "$PROFILE"
fi
if [[ "$current" != "-" ]]; then
    "$STRATA" runtime stop --profile "$current" --wait 180
fi
lock_clocks
exec "$STRATA" runtime start --profile "$PROFILE" --wait 300
