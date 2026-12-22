#!/usr/bin/env bash
# bench_matrix.sh — run the burn-kornia test suite + backend_benchmark across backends.
#
# Usage:
#   scripts/bench_matrix.sh [--dry-run] [backend ...]
#
# Backends: flex cuda wgpu cpu (default: all four, in that order).
#   flex -> default features; cuda/wgpu/cpu -> `--features <backend>`.
#
# --dry-run prints the planned commands and exits 0 without compiling or running.
#
# Environment notes:
#   * Select runtime backend with BURN_KORNIA_BACKEND=<backend> (read by tests/common
#     and examples/backend_benchmark.rs; default flex).
#   * On Jetson Orin NX, CPU/Flex builds need RUSTFLAGS="-C target-feature=+fp16".
#   * CUDA requires the llvm-sys =231.0.5 pin (already in Cargo.toml) and fails on
#     Orin NX (JetPack 5, glibc 2.31) due to CubeCL tracel-llvm requirements.
#   * CARGO_TARGET_DIR defaults to <repo>/target when unset.
set -euo pipefail

DRY_RUN=0
BACKENDS=()

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            usage
            exit 0
            ;;
        --dry-run|-n)
            DRY_RUN=1
            ;;
        -*)
            echo "bench_matrix: unknown option: $arg" >&2
            usage >&2
            exit 2
            ;;
        *)
            case "$arg" in
                flex|cuda|wgpu|cpu) BACKENDS+=("$arg") ;;
                *)
                    echo "bench_matrix: unknown backend: $arg (expected flex|cuda|wgpu|cpu)" >&2
                    exit 2
                    ;;
            esac
            ;;
    esac
done

if [ "${#BACKENDS[@]}" -eq 0 ]; then
    BACKENDS=(flex cuda wgpu cpu)
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"

run_cmd() {
    echo "+ $*"
    if [ "$DRY_RUN" -eq 0 ]; then
        "$@"
    fi
}

cd "$REPO_ROOT"

for b in "${BACKENDS[@]}"; do
    echo
    echo "============================================================"
    echo "backend: $b"
    echo "============================================================"

    FEATURE_ARGS=()
    if [ "$b" != "flex" ]; then
        FEATURE_ARGS=(--features "$b")
    fi

    if [ "$DRY_RUN" -eq 1 ]; then
        echo "+ BURN_KORNIA_BACKEND=$b cargo test${FEATURE_ARGS[*]:+ ${FEATURE_ARGS[*]}}"
        echo "+ BURN_KORNIA_BACKEND=$b cargo run --release${FEATURE_ARGS[*]:+ ${FEATURE_ARGS[*]}} --example backend_benchmark"
    else
        echo "-- test suite (BURN_KORNIA_BACKEND=$b)"
        run_cmd env BURN_KORNIA_BACKEND="$b" cargo test "${FEATURE_ARGS[@]}"
        echo "-- benchmark ($b, release)"
        run_cmd env BURN_KORNIA_BACKEND="$b" cargo run --release "${FEATURE_ARGS[@]}" --example backend_benchmark
    fi
done

echo
echo "bench_matrix: done (dry-run=$DRY_RUN)"
