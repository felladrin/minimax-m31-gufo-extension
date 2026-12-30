#!/bin/sh
# Inside gufo-runtime WITH the GPU (as run_session_fit_check.sh), on a GGUF with NVFP4 experts (unsloth's UD-IQ3_S):
# a prompt in one prefill pass must give the same first-token distribution as the same prompt fed one token at a time
# (--prefill-ubatch 1, the decode path). A pass stages the routed experts behind the cached ones (fill_staging), and
# each position needs the weight scale of the expert it holds there. Measured on UD-IQ3_S with this prompt (683 tokens,
# 2026-12-30): first-token KL 0.0170 when a pass read the scales by expert id (the code of #8), 0.00058 after the fix.
# Usage: run_prefill_check.sh MODEL_FIRST_SHARD [gufo serve llm options...]   (GUFO_EXTENSIONS_DIR set)
set -u
MODEL=$1; shift
EXTRA="$*"  # the serve options, without spaces inside one
T=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d)
LIMIT=${LIMIT:-0.004}
jq -n --rawfile t "$T/../third_party/llama.cpp/unicode.cpp" '{max_tokens: 1, temperature: 0, cache_prompt: false,
  logprobs: true, top_logprobs: 20,
  messages: [{role: "user", content: ("Here is some C++ source code:\n\n" + $t[:1500] + "\n\nIn one sentence, what does this code do?")}]}' \
  > $W/body.json
# run NAME [options]: serve, send the prompt, keep the first token's top-20 log-probabilities as {token: logprob}
run() {
  name=$1; shift
  gufo serve --host 127.0.0.1 --port 18090 llm --model "$MODEL" -c 8192 -j 1 --think off $EXTRA "$@" > $W/$name.log 2>&1 &
  pid=$!
  for _ in $(seq 1800); do
    curl -sf http://127.0.0.1:18090/ready > /dev/null 2>&1 && break
    kill -0 $pid 2> /dev/null || break
    sleep 1
  done
  id=$(curl -sf http://127.0.0.1:18090/v1/models | jq -r '.data[0].id')
  jq --arg id "$id" '.model = $id' $W/body.json |
    curl -sf http://127.0.0.1:18090/v1/chat/completions -H 'Content-Type: application/json' -d @- > $W/$name.json
  rc=$?
  kill $pid 2> /dev/null
  wait $pid 2> /dev/null
  if [ $rc != 0 ]; then echo "FAIL: no answer ($name)"; tail -5 $W/$name.log; exit 1; fi
  jq '.choices[0].logprobs.content[0].top_logprobs | map({(.token): .logprob}) | add' $W/$name.json > $W/$name.top
}
run pass
run tokens --prefill-ubatch 1
kl=$(jq -n --slurpfile p $W/pass.top --slurpfile q $W/tokens.top '$p[0] as $p | $q[0] as $q |
  ($p | [.[]] | min - 1) as $fp | ($q | [.[]] | min - 1) as $fq |
  [($p + $q) | keys[] | ($p[.] // $fp) as $a | ($q[.] // $fq) as $b | ($a | exp) * ($a - $b)] | add | if . < 0 then 0 else . end')
echo "prompt: $(jq '.usage.prompt_tokens' $W/pass.json) tokens; first token $(jq -c '.choices[0].logprobs.content[0].token' $W/pass.json) in one pass, $(jq -c '.choices[0].logprobs.content[0].token' $W/tokens.json) one token at a time; KL $kl"
if awk -v k="$kl" -v l="$LIMIT" 'BEGIN { exit !(k > l) }'; then
  echo "FAIL: first-token KL $kl over $LIMIT between one prefill pass and one token at a time"
  exit 1
fi
echo "PASS: first-token KL $kl is at most $LIMIT"
rm -rf $W
