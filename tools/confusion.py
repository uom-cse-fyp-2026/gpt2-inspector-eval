#!/usr/bin/env python3
"""True/false positives and negatives of the score-based inspector (and the old rules) on the
held-out prompts. Positive = "use 8-bit". Uses the deployed policy (calibrated on practice prompts).
  python3 tools/confusion.py results/llm/qwen3-0.6b/<run>
Two definitions of 'actually best':
  safe  : the real 8-bit error is at most 3%
  score : 8-bit beats 32-bit when the score is computed with the REAL error instead of the predicted one"""
import json
import sys
from pathlib import Path

BUDGET = 0.03
folder = Path(sys.argv[1])

policy = {}
for line in (folder / "scored-policy.txt").read_text().splitlines():
    f = line.split()
    if f:
        policy[int(f[0]), int(f[1])] = dict(slope=float(f[2]), intercept=float(f[3]), k=int(f[4]),
                                            fast=float(f[5]), slow=float(f[6]))
old = {(r["layer"], r["projection"]): r for r in json.loads((folder / "policy.json").read_text())["rows"]}

def load(name):
    rows = []
    for line in open(folder / f"held-out-{name}.tsv"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "op":
            rows.append(dict(point=(int(f[2]), int(f[3])), peak=float(f[6]), res=float(f[7]), err=float(f[8])))
    return rows

def clamp(x):
    return min(max(x, 0.0), 1.0)

def score_picks_8bit(r, error):
    p = policy[r["point"]]
    return p["fast"] * (1 - clamp(error)) ** p["k"] > p["slow"]

def new_decision(r):
    p = policy[r["point"]]
    return score_picks_8bit(r, p["slope"] * r["res"] + p["intercept"])

def old_decision(r):
    p = old[r["point"]]
    return bool(p["enabled"] and r["peak"] <= p["peak_limit"] and r["res"] <= p["residual_limit"])

truths = {"safe (real error <= 3%)": lambda r: r["err"] <= BUDGET,
          "score (real-error score says 8-bit)": lambda r: score_picks_8bit(r, r["err"])}
deciders = {"new score": new_decision, "old rules": old_decision}

def pct(a, b):
    return f"{a / b:6.1%}" if b else "   n/a"

for truth_name, truth in truths.items():
    print(f"\n=== 8-bit is 'actually best' when: {truth_name} ===")
    print(f"{'decision':10} {'inputs':6} {'TP':>7} {'FP':>7} {'FN':>7} {'TN':>7}  {'precision':>9} {'recall':>7} {'false-pos rate':>14}")
    for dname, decide in deciders.items():
        for kind in ("clean", "spike", "mixed"):
            tp = fp = fn = tn = 0
            for r in load(kind):
                chose, best = decide(r), truth(r)
                tp += chose and best
                fp += chose and not best
                fn += (not chose) and best
                tn += (not chose) and not best
            print(f"{dname:10} {kind:6} {tp:7d} {fp:7d} {fn:7d} {tn:7d}  {pct(tp, tp + fp):>9} {pct(tp, tp + fn):>7} {pct(fp, fp + tn):>14}")
print("\nTP: chose 8-bit and it was best. FP: chose 8-bit but it was not best. "
      "FN: chose 32-bit but 8-bit was best. TN: chose 32-bit and 8-bit was not best.")
