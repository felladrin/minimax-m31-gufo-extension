#!/usr/bin/env python3
"""Compare mm31's greedy tokens and top-5 log-probabilities with a llama.cpp reference (ref.py).

Usage: compare.py MM31_OUT REF_JSON
Prints the first divergence, the token agreement up to it, and the mean absolute difference of the
greedy token's log-probability while both sequences agree. Exit status 1 when the first token differs.
"""
import json
import re
import sys

mine = []
for line in open(sys.argv[1]):
    m = re.match(r"token (\d+): (.*)", line)
    if m:
        top = [(int(a), float(b)) for a, b in (x.split("=") for x in m.group(2).split())]
        mine.append((int(m.group(1)), top))
ref = json.load(open(sys.argv[2]))["steps"]
n = min(len(mine), len(ref))
agree, diffs = 0, []
for i in range(n):
    rt, rtop = ref[i]["token"], dict((t, lp) for t, lp in ref[i]["top"])
    mt, mtop = mine[i][0], dict(mine[i][1])
    if rt != mt:
        print(f"diverges at step {i}: mine {mt} ({mtop.get(mt):.4f}, ref gives it {rtop.get(mt)}), ref {rt} ({rtop[rt]:.4f}, mine gives it {mtop.get(rt)})")
        break
    agree += 1
    diffs.append(abs(mtop[mt] - rtop[rt]))
print(f"agree on {agree}/{n} greedy tokens; mean |dlogprob| of the greedy token {sum(diffs) / max(1, len(diffs)):.4f}, max {max(diffs, default=0):.4f}")
sys.exit(0 if agree > 0 else 1)
