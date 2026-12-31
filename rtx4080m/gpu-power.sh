#!/usr/bin/env bash
# RTX 4080 Laptop GPU power limit on the OMEN 17-ck2xxx (board 8BAD) under Linux: HP's cTGP switch, as OMEN Gaming Hub sets it on Windows.
#
#   gpu-power.sh status    what the firmware and the driver say now
#   gpu-power.sh on        cTGP on:  175 W (115 W base + 35 W cTGP + 25 W Dynamic Boost)
#   gpu-power.sh off       cTGP off: 140 W (115 W base + 25 W Dynamic Boost; what Linux has after a cold boot)
#
# Measured with Strata (Qwen4-35B-A3B UD-IQ4_XS): 175 W gives the same tokens/s (decode is memory-bound, prefill reaches 90 C and is
# held by temperature) and 5-9 C more, so off is the everyday setting.
# It sends the HP BIOS WMI GPU thermal-modes queries (GET 0x21 / SET 0x22) through two small kernel modules (rtx4080m/tools/hp_gpu_modes),
# built for the running kernel and signed with a configured, enrolled MOK key the first time (Secure Boot), then loaded and removed at once.
set -Eeuo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SRC="${HP_GPU_MODES_SRC:-$HERE/tools/hp_gpu_modes}"
KVER="$(uname -r)"
OUT="${HP_GPU_MODES_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/strata/hp-gpu-modes}/$KVER"
MOK_KEY="${HP_GPU_MODES_MOK_KEY:-/var/lib/shim-signed/mok/MOK.priv}"
MOK_CERT="${HP_GPU_MODES_MOK_CERT:-/var/lib/shim-signed/mok/MOK.der}"
SIGN="${HP_GPU_MODES_SIGN:-auto}"

usage() {
    echo "Usage: $0 status|on|off"
    echo "Requires Linux, OMEN board 8BAD, kernel headers and sudo."
    echo "HP_GPU_MODES_SIGN=auto|1|0 controls MOK signing (default: auto)."
}
[[ "$#" -eq 1 ]] || { usage >&2; exit 2; }
case "$1" in -h|--help) usage; exit 0 ;; status|on|off) ;; *) usage >&2; exit 2 ;; esac

board="$(cat /sys/class/dmi/id/board_name 2>/dev/null || true)"
[[ "$board" == 8BAD ]] || { echo "[ERROR] OMEN 17-ck2xxx board 8BAD required (detected: ${board:-unknown})" >&2; exit 1; }
case "$SIGN" in
    auto)
        if [[ -f "$MOK_CERT" ]] || { command -v mokutil >/dev/null && mokutil --sb-state | grep -qi '^SecureBoot enabled'; }; then
            SIGN=1
        else
            SIGN=0
        fi
        ;;
    1|0) ;;
    *) usage >&2; exit 2 ;;
esac
# Keep signed and unsigned modules separate.
OUT="$OUT/sign-$SIGN"

# the two modules for the running kernel, built and signed once
build() (
    [[ -s "$OUT/hp_gpu_modes_read.ko" && -s "$OUT/hp_gpu_modes_set.ko" ]] && return 0
    echo "[gpu-power] building the HP WMI modules for kernel $KVER (once) ..."
    [[ -f "$SRC/hp_gpu_modes_set.c" ]] || { echo "[ERROR] module source not found: $SRC" >&2; exit 1; }
    local tmp
    tmp="$(mktemp -d)"
    trap 'rm -rf -- "$tmp"' EXIT
    cp "$SRC"/hp_gpu_modes_read.c "$SRC"/hp_gpu_modes_set.c "$SRC"/Makefile "$tmp"/
    make -s -C "/lib/modules/$KVER/build" M="$tmp" modules || { echo "[ERROR] building the modules failed (kernel headers for $KVER?)" >&2; exit 1; }
    if [[ "$SIGN" == 1 ]]; then
        for m in hp_gpu_modes_read hp_gpu_modes_set; do
            sudo "/lib/modules/$KVER/build/scripts/sign-file" sha256 "$MOK_KEY" "$MOK_CERT" "$tmp/$m.ko"
        done
    fi
    mkdir -p "$OUT"
    cp "$tmp"/hp_gpu_modes_read.ko "$tmp"/hp_gpu_modes_set.ko "$OUT"/
)

# load a module (its init does the query), drop it again, print what it said
run() {
    local mod="$1"; shift
    local before
    before="$(sudo dmesg | wc -l)"
    sudo insmod "$OUT/$mod.ko" "$@"
    sudo rmmod "$mod"
    sudo dmesg | tail -n +"$((before + 1))" | grep -E "$mod:" | sed -E "s/^\[[ 0-9.]+\] $mod: /  firmware: /"
}

limit() { nvidia-smi --query-gpu=enforced.power.limit,power.default_limit,power.max_limit --format=csv,noheader 2>/dev/null | head -1; }

build
case "$1" in
    status) run hp_gpu_modes_read | grep "0x21" ;;
    on)     run hp_gpu_modes_set ctgp=1 ppab=1 dstate=1 ;;
    off)    run hp_gpu_modes_set ctgp=0 ppab=1 dstate=1 ;;
esac
sleep 1
echo "  driver: power limit $(limit)" | sed "s|, | (default |; s|, | max |; s|W$|W)|"
