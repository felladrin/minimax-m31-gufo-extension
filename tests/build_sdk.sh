#!/bin/sh
# Inside gufo-runtime: configure Gufo's SDK with this extension (as `gufo extension install` does) and build
# the vendored ggml libraries the CPU checks link (run_cpu_tests.sh, run_vision_check.sh).
# Usage: build_sdk.sh BUILD_DIR [TARGETS...]   (default targets: ggml-base ggml-cpu)
set -e
B=$1; shift
[ -n "$B" ] || { echo "usage: build_sdk.sh BUILD_DIR [TARGETS...]"; exit 1; }
SDK=/lib/gufo/sdk
E=$(cd "$(dirname "$0")/.." && pwd)
# The SDK's toolchain environment (HIP paths and the Nix wrappers' settings); CMake's HIP check needs it.
eval "$(sed -n 's/^ *"\([A-Z][A-Z0-9_]*\)" : \("[^"]*"\),*$/export \1=\2/p' $SDK/sdk.json)"
CMAKE=$(sed -n 's/.*"cmake" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
NINJA=$(ls /nix/store/*-ninja-*/bin/ninja | head -1)
if [ ! -f "$B/build.ninja" ]; then
  "$CMAKE" -S $SDK -B "$B" -C $SDK/profile.cmake -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" \
    -DGUFO_EXTENSION_DIRS="$E" -DGUFO_EXTENSION_MODULES=minimax_m31
fi
"$CMAKE" --build "$B" --target ${@:-ggml-base ggml-cpu}
