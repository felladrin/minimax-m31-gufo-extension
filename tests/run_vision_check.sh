#!/bin/sh
# Vision encoder check inside gufo-runtime, CPU only (no GPU): builds llama.cpp's reference
# (tests/reference/image_embd.cpp, against a CPU-only llama.cpp build with the mtmd library) and the
# extension's check (tests/vision_check.cpp, on the vendored ggml's CPU backend), encodes the synthetic
# images of make_vision_images.py with both, with and without flash attention, and compares the rows:
# exactly with the check linked against the reference's own ggml (graph and preprocessing), and within
# BF16 tolerance on the vendored ggml (the module's kernels).
# Usage: run_vision_check.sh MODEL_FIRST_SHARD MMPROJ EXT_BUILD_DIR LLAMA_SRC LLAMA_CPU_BUILD IMAGE_DIR
#   IMAGE_DIR: written by make_vision_images.py (the runtime image has no Python).
#   EXT_BUILD_DIR: an SDK build of this extension (its vendored libggml-base.a and libggml-cpu.a).
set -e
MODEL=$1; MMPROJ=$2; B=$3; L=$4; LB=$5; IMG=$6
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
GG=$(dirname "$(find "$B" -name libggml-base.a | head -1)")
W=$(mktemp -d)
$CXX -std=c++17 -O2 -o $W/image_embd $T/reference/image_embd.cpp -I$L/include -I$L/tools/mtmd -I$L/ggml/include \
  -L$LB/bin -lmtmd -lllama -lggml -lggml-base
FLAGS="-std=c++20 -O2 -include $SDK/support/libstdcxx_noinline.hpp -I$E/src -I$SDK/include -I$SDK/public-include"
SRC="$T/vision_check.cpp $E/src/vision.cpp $E/src/vision_encoder.cpp"
$CXX $FLAGS -o $W/check_close $SRC -I$E/third_party/ggml/include -I$B/generated $GG/libggml-cpu.a $GG/libggml-base.a \
  -fopenmp -lpthread
$CXX $FLAGS -o $W/check_exact $SRC -I$L/ggml/include -L$LB/bin -lggml-cpu -lggml-base -lpthread
export LD_LIBRARY_PATH=$LB/bin
fail=0
for fa in nofa fa; do
  args=""
  for img in native resized capped tiny; do
    $W/image_embd "$MODEL" "$MMPROJ" $IMG/$img.ppm $W/$img.$fa.f32 $fa > $W/log 2>&1 || { tail -5 $W/log; exit 1; }
    tail -1 $W/log
    args="$args $IMG/$img.ppm $W/$img.$fa.f32"
  done
  [ $fa = fa ] && flag=fa || flag=
  echo "== flash attention: $fa, reference's ggml"
  $W/check_exact "$MMPROJ" exact $flag $args || fail=1
  echo "== flash attention: $fa, vendored ggml"
  $W/check_close "$MMPROJ" close $flag $args || fail=1
done
rm -rf $W
[ $fail = 0 ] && echo "PASS: vision encoder matches llama.cpp" || { echo "FAIL"; exit 1; }
