#!/usr/bin/env python3
"""Does a better error predictor make the score-based decision more accurate?
Fits three predictors on the CALIBRATION traces and tests them on the HELD-OUT traces, using the
same k and speeds as the deployed score policy (so only the predictor changes).
  python3 tools/predictors.py results/llm/qwen3-0.6b/<run>
  A: error = a*loss + c                       (what is deployed now)
  B: error = a*loss + b*peak_to_rms + c
  C: log(error) = a*log(loss) + b*log(peak_to_rms) + c"""
import json
import math
import sys
from pathlib import Path

BUDGET = 0.03
EPS = 1e-9
run = Path(sys.argv[1])
policy_dir = Path(json.loads((run / "manifest.json").read_text())["policy"])

def load(path):
    rows = []
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if f[0] == "op":
            rows.append(dict(point=(int(f[2]), int(f[3])), prms=float(f[6]), loss=float(f[7]), err=float(f[8])))
    return rows

calibration = [r for name in ("normal", "spike", "mixed") for r in load(policy_dir / f"calibrate-{name}.tsv")]
held = {kind: load(run / f"held-out-{kind}.tsv") for kind in ("clean", "spike", "mixed")}

score_policy = {}
for line in (run / "scored-policy.txt").read_text().splitlines():
    f = line.split()
    if f:
        score_policy[int(f[0]), int(f[1])] = dict(k=int(f[4]), fast=float(f[5]), slow=float(f[6]))

def solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        if abs(m[i][i]) < 1e-18:
            m[i][i] = 1e-18
        for r in range(i + 1, n):
            factor = m[r][i] / m[i][i]
            for c in range(i, n + 1):
                m[r][c] -= factor * m[i][c]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (m[i][n] - sum(m[i][c] * x[c] for c in range(i + 1, n))) / m[i][i]
    return x

def least_squares(features, targets):
    size = len(features[0])
    a = [[sum(f[i] * f[j] for f in features) for j in range(size)] for i in range(size)]
    b = [sum(f[i] * t for f, t in zip(features, targets)) for i in range(size)]
    for i in range(size):
        a[i][i] += 1e-12
    return solve(a, b)

PREDICTORS = {
    "A loss only": (lambda r: [r["loss"], 1.0], lambda r: r["err"], lambda w, x: w[0] * x[0] + w[1]),
    "B loss + peak": (lambda r: [r["loss"], r["prms"], 1.0], lambda r: r["err"],
                      lambda w, x: w[0] * x[0] + w[1] * x[1] + w[2]),
    "C log-log": (lambda r: [math.log(r["loss"] + EPS), math.log(r["prms"] + EPS), 1.0],
                  lambda r: math.log(r["err"] + EPS),
                  lambda w, x: math.exp(w[0] * x[0] + w[1] * x[1] + w[2])),
}

fitted = {}
for name, (feat, target, _) in PREDICTORS.items():
    by_point = {}
    for r in calibration:
        by_point.setdefault(r["point"], []).append(r)
    fitted[name] = {p: least_squares([feat(r) for r in rows], [target(r) for r in rows]) for p, rows in by_point.items()}

def predict(name, r):
    feat, _, model = PREDICTORS[name]
    return min(max(model(fitted[name][r["point"]], feat(r)), 0.0), 1.0)

def picks_8bit(r, error):
    p = score_policy[r["point"]]
    return p["fast"] * (1 - min(max(error, 0.0), 1.0)) ** p["k"] > p["slow"]

def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")

print("ERROR PREDICTION on held-out prompts (fitted on calibration prompts only)")
print(f"{'predictor':14} {'inputs':8} {'correlation':>11} {'mean abs error':>15}")
for name in PREDICTORS:
    for kind, rows in (("clean", held["clean"]), ("all", [r for v in held.values() for r in v])):
        pred = [predict(name, r) for r in rows]
        real = [r["err"] for r in rows]
        print(f"{name:14} {kind:8} {pearson(pred, real):11.3f} {sum(abs(p - e) for p, e in zip(pred, real)) / len(rows):15.5f}")

def pct(a, b):
    return f"{a / b:6.1%}" if b else "   n/a"

truths = {"score (real-error score says 8-bit)": lambda r: picks_8bit(r, r["err"]),
          "safe (real error <= 3%)": lambda r: r["err"] <= BUDGET}
for truth_name, truth in truths.items():
    print(f"\n=== 8-bit is 'actually best' when: {truth_name} ===")
    print(f"{'predictor':14} {'inputs':6} {'TP':>7} {'FP':>7} {'FN':>7} {'TN':>7}  {'precision':>9} {'recall':>7} {'false-pos rate':>14}")
    for name in PREDICTORS:
        for kind in ("clean", "spike", "mixed"):
            tp = fp = fn = tn = 0
            for r in held[kind]:
                chose, best = picks_8bit(r, predict(name, r)), truth(r)
                tp += chose and best
                fp += chose and not best
                fn += (not chose) and best
                tn += (not chose) and not best
            print(f"{name:14} {kind:6} {tp:7d} {fp:7d} {fn:7d} {tn:7d}  {pct(tp, tp + fp):>9} {pct(tp, tp + fn):>7} {pct(fp, fp + tn):>14}")
