#!/bin/sh
# Build and run the CPU-only checks inside gufo-runtime (SDK headers, no GPU).
# Usage: run_cpu_tests.sh MODEL_FIRST_SHARD EXT_BUILD_DIR [VAL_DIR]
#        run_cpu_tests.sh --dialect EXT_BUILD_DIR   (only the checks that need no weights: options and the tool
#        dialect; CI runs this)
#   EXT_BUILD_DIR: an SDK build of this extension (its vendored libggml-base.a and generated headers).
#   VAL_DIR: short.tokens, mid.tokens and long.tokens, the validation prompts as llama.cpp templates and
#   tokenizes them (proto/ref.py writes them), for tokenizer_check.
set -e
MODEL=$1; B=$2; VAL=${3:-}
SDK=/lib/gufo/sdk
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' $SDK/sdk.json | head -1)
T=$(cd "$(dirname "$0")" && pwd); E=$(dirname "$T")
GG=$(find "$B" -name libggml-base.a | head -1)
W=$(mktemp -d)
FLAGS="-std=c++20 -O2 -include $SDK/support/libstdcxx_noinline.hpp -I$E/src -I$T -I$E/third_party/llama.cpp \
  -I$E/third_party/ggml/include -I$SDK/include -I$SDK/public-include -I$B/generated"
SRC="$E/src/tokenizer.cpp $E/src/chat_template.cpp $E/src/config.cpp $E/src/vision.cpp $E/third_party/llama.cpp/unicode.cpp \
  $E/third_party/llama.cpp/unicode-data.cpp"
$CXX $FLAGS -o $W/conformance $T/conformance.cpp $SRC $E/src/text_contract.cpp $GG -fopenmp -lpthread
if [ "$MODEL" = --dialect ]; then
  $W/conformance --dialect
  rm -rf $W
  exit 0
fi
$W/conformance "$MODEL" "$T"
# tokenizer_check must fail, not skip, on a token file that is not a one-user-message prompt
$CXX $FLAGS -o $W/tokenizer_check $T/tokenizer_check.cpp $SRC $GG -fopenmp -lpthread
echo "1 2 3" > $W/unexpected.tokens
if $W/tokenizer_check "$MODEL" $W/unexpected.tokens > $W/unexpected.log 2>&1; then
  cat $W/unexpected.log; echo "FAIL: tokenizer_check accepted an unexpected token file"; exit 1
fi
echo "tokenizer_check refuses an unexpected token file"
if [ -n "$VAL" ]; then
  $W/tokenizer_check "$MODEL" $VAL/short.tokens $VAL/mid.tokens $VAL/long.tokens
fi
rm -rf $W
