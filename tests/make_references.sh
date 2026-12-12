#!/bin/sh
# Regenerate the independent reference fixtures in tests/data, inside gufo-runtime, from a CPU-only
# llama.cpp (no GPU): llama-tokenize (vocab only) for the tokenizer corpus and llama.cpp's Jinja engine
# for the chat template. Usage: make_references.sh MODEL_FIRST_SHARD LLAMA_SRC LLAMA_CPU_BUILD
# Never regenerate these together with a change to the code they check.
set -e
MODEL=$1; L=$2; LB=$3
T=$(cd "$(dirname "$0")" && pwd); D=$T/data
CXX=$(sed -n 's/.*"cxx" : "\(.*\)",*/\1/p' /lib/gufo/sdk/sdk.json | head -1)
W=$(mktemp -d)
$CXX -std=c++17 -O1 -o $W/render_template $T/reference/render_template.cpp \
  -I$L/common -I$L/include -I$L/ggml/include -I$L/vendor -L$LB/bin -lllama-common -lllama -lggml -lggml-base
export LD_LIBRARY_PATH=$LB/bin
$W/render_template $D/chat_template.jinja $D/template_cases.txt > $D/template_ref.txt
tok() { $LB/bin/llama-tokenize -m "$MODEL" -f "$1" --ids --log-disable --no-escape $2 2>/dev/null | tail -1 | tr -d '[],'; }
: > $D/tokenizer_ref.txt
i=0
grep -v '^## ' $D/tokenizer_corpus.txt | while IFS= read -r line; do
  printf '%b' "$line" > $W/case.txt
  echo "$(tok $W/case.txt --no-parse-special)" >> $D/tokenizer_ref.txt
done
: > $D/template_ref_tokens.txt
awk -v w=$W '/^### END$/{close(f); next} /^### /{n++; f=sprintf("%s/t%03d.txt", w, n); first=1; next} {if(!first) printf "\n" > f; printf "%s", $0 > f; first=0}' $D/template_ref.txt
for f in $W/t*.txt; do echo "$(tok $f)" >> $D/template_ref_tokens.txt; done
rm -rf $W
echo "references: $(wc -l < $D/tokenizer_ref.txt) corpus lines, $(grep -c '^### END' $D/template_ref.txt) conversations"
