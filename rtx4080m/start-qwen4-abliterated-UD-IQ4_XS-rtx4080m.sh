#!/usr/bin/env bash
# Qwen4-35B-A3B abliterated UD-IQ4_XS on the RTX4080M-32G fork engine (RTX 4080 Laptop GPU 12 GB, i9-13900HX, 32 GB RAM).
#
#   ./start-qwen4-abliterated-UD-IQ4_XS-rtx4080m.sh            start (or report) the server on port 8080
#   ./start-qwen4-abliterated-UD-IQ4_XS-rtx4080m.sh --plan     show what would start, start nothing
#   ./start-qwen4-abliterated-UD-IQ4_XS-rtx4080m.sh --stop     stop it
#   ./start-qwen4-abliterated-UD-IQ4_XS-rtx4080m.sh --serve-port N   run the server in the foreground on port N (for start-combine-rtx4080m.sh's llama-swap)
#
#   STRATA_CONTEXT=512k (default) | 256k | 64k | 1m ...    the context window, as the stock script
#   STRATA_DRAFT=mtp (default) | dflash2 | off              the drafter: MTP (the model's own blk.40), DFlash2 (faster on code / JSON,
#                                                           slower on Chinese prose) or none (the stock engine's lookup drafts only)
#   STRATA_LOCK_CLOCKS=0 (default) | 1                       pin the GPU clock floor first (needs passwordless sudo for nvidia-smi); --stop resets it
#
# What differs from start-qwen4-abliterated-UD-IQ4_XS.sh: the engine (this fork, sm_89 build), --prefill 8192 instead of 4096, and a
# drafter.  The model files, the pack and the data folder are the stock install's and are not written to.  Everything this script makes
# lives in $WORK.
set -Eeuo pipefail

usage() {
    printf 'Usage: %s [--plan|--stop|--serve-port PORT]\n' "$0"
    echo "Set STRATA_BIN for the Terminal and STRATA_RTX4080M_QWEN4_PROFILE for the prepared base profile."
    echo "Set STRATA_RTX4080M_ENGINE for the matching CUDA engine."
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

ENGINE="$(absolute_path "${STRATA_RTX4080M_ENGINE:-$WORK/engine/strata}")"
[[ -x "$ENGINE" ]] || { echo "[ERROR] CUDA engine not found: $ENGINE (see $HERE/README.md)" >&2; exit 1; }
BASE_PROFILE="${STRATA_RTX4080M_QWEN4_PROFILE:-launch-qwen4-abliterated-ud-iq4-xs}"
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

export STRATA_CONTEXT="${STRATA_CONTEXT:-512k}"
DRAFT="${STRATA_DRAFT:-mtp}"
case "$DRAFT" in mtp|dflash2|off) ;; *) echo "[ERROR] STRATA_DRAFT must be mtp, dflash2 or off" >&2; exit 2 ;; esac

COMBINED_CACHE=
if [[ "$MODE" == serve ]]; then
    COMBINED_CACHE="$(checked_combined_cache)"
fi

PROFILE="$(
    cd "$TERMINAL"
    "$PY" - "$STRATA" "$BASE_PROFILE" "$WORK" "$ENGINE" "$DRAFT" "$MODE" "$COMBINED_CACHE" "$HOST" "$PORT" "$SRC" <<'PYCODE'
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from strata_cli.launch.catalog import Catalog
from strata_cli.launch.settings import parse_context
from strata_control import profiles, qwen4_family, qwen4_fit

strata, base_name, work, engine, draft, mode, cache_dir, host, port, src = sys.argv[1:]
try:
    context = parse_context(os.environ["STRATA_CONTEXT"])
except (ValueError, OverflowError) as error:
    raise SystemExit(str(error)) from None

base, _ = profiles.load(base_name)
config = profiles.read_run_config(Path(base["source_config"]))
build = config.get("base_model")
if str(build).upper() != "UD-IQ4_XS":
    raise SystemExit("The base profile must use Qwen4-35B-A3B UD-IQ4_XS.")
maximum = qwen4_fit.max_context_for(build)
if context > maximum:
    raise SystemExit(f"Requested {context} tokens. The {build} limit is {maximum}.")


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
try:
    model = Path(args[args.index("--native") + 1])
except (ValueError, IndexError):
    raise SystemExit("The base Qwen4 profile must use a native GGUF.") from None
shard = re.fullmatch(r"(.+-)([0-9]{5})-of-([0-9]{5})\.gguf", model.name)
if shard:
    if shard[2] != "00001":
        raise SystemExit("The base Qwen4 profile must point to the first GGUF shard.")
    files = [model.with_name(f"{shard[1]}{i:05d}-of-{shard[3]}.gguf")
             for i in range(1, 1 + int(shard[3]))]
else:
    files = [model]
for file in files:
    if not file.is_file() or not file.stat().st_size:
        raise SystemExit(f"Prepare the base Qwen4 profile first. File missing or empty: {file}")

base_args = list(args)
prepared_mtp = Path(base_args[base_args.index("--mtp") + 1]) if "--mtp" in base_args else None
mtp_rt = Path(work) / "mtp-rt-blk40"
mtp_source = os.environ.get("STRATA_RTX4080M_QWEN4_MTP_GGUF")
if not mtp_source and not shard and prepared_mtp and (prepared_mtp / "dense.bin").is_file():
    mtp_rt = prepared_mtp
df2_data = Path(work) / "df2-data"
df2 = df2_data / "dflash2"
if draft == "mtp" and mode != "plan" and not (mtp_rt / "dense.bin").is_file():
    if not mtp_source and not shard:
        raise SystemExit("Prepare the MTP drafter in the base profile, or set STRATA_RTX4080M_QWEN4_MTP_GGUF to the full model's first shard or MTP sidecar.")
    mtp_source = Path(mtp_source).expanduser().resolve() if mtp_source else model
    # Stage the extraction so an interrupted run can be retried.
    mtp_rt.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=mtp_rt.parent) as stage:
        target = Path(stage) / "mtp"
        subprocess.run([sys.executable, str(Path(src) / "terminal/tools/qwen4_mtp_rt.py"),
                        "--gguf", str(mtp_source), "--out", str(target), "--experts", "native"],
                       stdout=sys.stderr, check=True)
        shutil.copyfile(Path("data") / "draft_vocab.bin", target / "draft_vocab.bin")
        try:
            target.rename(mtp_rt)
        except OSError:
            if not (mtp_rt / "dense.bin").is_file():
                raise
if draft == "dflash2" and mode != "plan" and not (df2 / "qwen4-35b-a3b-dflash2.q4_0-selq4.pack").is_file():
    from strata_control import drafting_fetch
    with contextlib.redirect_stdout(sys.stderr):
        df2_pack = drafting_fetch.ensure_qwen4(df2_data, engine=engine)
else:
    df2_pack = df2 / "qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
for flag in ("--max-context", "--kv-resident", "--prefill", "--spec", "--spec-min-p", "--mtp", "--mtp-q4", "--draft", "--draft-model",
             "--draft-fallback", "--mtp-draft-vocab", "--draft-tap", "--draft-conf", "--pool-workers"):
    args = without(args, flag)
if mode == "plan":
    with tempfile.TemporaryDirectory() as plan_root:
        computer = Catalog(root=plan_root).computer()
else:
    computer = Catalog().computer()
kv = args[args.index("--kv") + 1]
args += ["--max-context", str(context)]
# the same long-context KV placement heuristic as the GGUF installer and the stock start script
args += qwen4_family.kv_resident_args(computer.main_vram_gb, computer.ram_gb, context, kv=kv)
# RTX4080M-32G: 8192-token prompt chunks (the experts that do not fit in VRAM cross the link once per chunk: 16K/32K prompts +29%)
args += ["--prefill", "8192"]
# 19 CPU expert workers (7 P-cores + 12 E-cores; the engine picks 15 by itself): the 2-3 token rows of an MTP window make the Q4_K down rows
# compute-bound on AVX2, so more cores help (decode +3-6%); 23 is level with 19, 31 (with the second threads of the P-cores) is slower
args += ["--pool-workers", "19"]
if draft == "mtp":
    # the 106K-token subset of the draft head as Q4_0 (116.8 MiB read per draft step instead of 170.3): it only changes which drafts are
    # proposed, the target model checks every one (decode +2-8%)
    args += ["--mtp", str(mtp_rt), "--spec", "3", "--spec-min-p", "0.5", "--mtp-q4", "head"]
elif draft == "dflash2":
    args += ["--draft", "dflash2", "--draft-model", str(df2_pack), "--draft-fallback", "none",
             "--mtp-draft-vocab", f"{df2}/draft_vocab.bin", "--draft-tap", "block-input", "--spec", "6", "--draft-conf", "0.35"]
else:
    args += ["--spec", "2"]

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

tag = f"{context}-{draft}" + ("-combine" if cache_dir else "")
tag += f"-p{port}"
config["exe"] = engine
config["host"], config["port"] = host, int(port)
for key in ("api_key", "api_keys"):
    config.pop(key, None)
config["args"] = args
config["args_written"] = list(args)          # nothing here counts as a hand-set option (server user_args)
config["drafting"] = "manual" if draft != "off" else "off"
config["mtp"] = draft != "off"
for key in ("qwen4_mtp", "qwen4_mtp_mode", "qwen4_mtp_spec"):
    config.pop(key, None)
logs = Path(work) / "logs"
config["log"] = str(logs / f"strata-rtx4080m-{tag}.log")
config["display_name"] = f"{config.get('display_name', 'Qwen4-35B-A3B')} (RTX4080M, {draft})"

if mode == "plan":
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as temp:
        json.dump(config, temp)
        temp.flush()
        result = subprocess.run([strata, "serve", "--profile", temp.name, "--plan"], stdout=sys.stderr)
    if result.returncode:
        raise SystemExit(result.returncode)
    print(f"RTX4080M preview: {context} tokens, drafter {draft}, address {host}:{port}.", file=sys.stderr)
    print("-")
    raise SystemExit(0)

logs.mkdir(mode=0o700, parents=True, exist_ok=True)
folder = Path(work) / "launch-contexts"
folder.mkdir(mode=0o700, exist_ok=True)
path = folder / f"{tag}.json"
content = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
if not path.exists() or path.read_text() != content:
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as temp:
        temp.write(content)
    os.replace(temp.name, path)
target = f"rtx4080m-qwen4-{tag}"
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
