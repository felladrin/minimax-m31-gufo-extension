#!/usr/bin/env python3
"""Reference tokens and log-probabilities from a llama.cpp server for the prefill_bench prompt.

Usage: ref.py BASE_URL CHARS OUT_PREFIX [N_PREDICT]
Writes OUT_PREFIX.tokens (the chat-templated prompt's token ids) and OUT_PREFIX.ref.json
(greedy tokens with the top-5 log-probabilities, from llama.cpp's /completion on those ids).
"""
import glob
import json
import os
import sys
import urllib.request

base, chars, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
n_predict = int(sys.argv[4]) if len(sys.argv) > 4 else 16
text = ""
for f in sorted(glob.glob(os.path.expanduser("~/big-moe-eval/ds4/*.c"))):
    text += open(f, errors="replace").read()
    if len(text) >= chars:
        break
prompt = "Here is some C source code:\n\n" + text[:chars] + "\n\nIn one sentence, what does this code do?"
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(op.open(req, timeout=7200))


templated = post("/apply-template", {"messages": [{"role": "user", "content": prompt}]})["prompt"]
tokens = post("/tokenize", {"content": templated, "add_special": True, "parse_special": True})["tokens"]
open(out + ".tokens", "w").write(" ".join(map(str, tokens)) + "\n")
r = post("/completion", {"prompt": tokens, "n_predict": n_predict, "temperature": 0, "n_probs": 5,
                         "cache_prompt": False, "samplers": ["top_k"], "top_k": 1})
steps = []
for p in r.get("completion_probabilities", []):
    steps.append({"token": p["id"], "top": [[t["id"], t["logprob"]] for t in p["top_logprobs"]]})
json.dump({"n_prompt": len(tokens), "steps": steps, "timings": r.get("timings")}, open(out + ".ref.json", "w"))
print(f"{out}: {len(tokens)} prompt tokens, {len(steps)} reference steps, first {[s['token'] for s in steps[:8]]}")
