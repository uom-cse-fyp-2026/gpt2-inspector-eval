#!/usr/bin/env python3
"""Precision and recall of the scored inspector's 8-bit choice on held-out evaluation prompts.

Every call is measured with both 8-bit and 32-bit inputs (probe mode), then the calibrated
decision is replayed. "Positive" means 8-bit was the right choice. Two definitions of right:
  score     the same score rule, using the measured error instead of the predicted one
  error<=X  the measured relative error of 8-bit is at most X
"""
import csv

import gpt2_eval as g

STRESSES = ("clean", "outlier", "spike", "mixed")
LIMITS = (0.01, 0.03)


def main():
    g.THREADS = min(8, len(g.os.sched_getaffinity(0)))
    policy = {}
    for line in (g.OUT / "scored-policy.txt").read_text().split("\n"):
        if line:
            layer, proj, slope, intercept, k, fast, slow = line.split()[:7]
            policy[int(layer), int(proj)] = (float(slope), float(intercept), int(k), float(fast), float(slow))
    requests = [g.request(r["id"], r["text"]) for r in g.prompts()["evaluation"]]
    rows = []
    with g.locked(g.DEPS / "llm-run.lock"):
        g.fix_converter()
        deployment = g.prepare("gpt2")[1]
        for stress in STRESSES:
            print(f"measuring {stress}", flush=True)
            decisions = []  # (predicted 8-bit, right by score, measured error)
            for layer, proj, residual, error, *_ in g.native("probe", deployment, requests, stress)["ops"]:
                slope, intercept, k, fast, slow = policy[layer, proj]
                predicted = min(max(slope * residual + intercept, 0.0), 1.0)
                decisions.append((fast * (1 - predicted) ** k > slow,
                                  fast * (1 - min(max(error, 0.0), 1.0)) ** k > slow, error))
            truths = {"score": [d[1] for d in decisions]}
            truths.update({f"error<={limit:.0%}": [d[2] <= limit for d in decisions] for limit in LIMITS})
            for name, truth in truths.items():
                for method, chosen in (("scored", [d[0] for d in decisions]),
                                       ("always-8-bit", [True] * len(decisions))):
                    hit = sum(c and t for c, t in zip(chosen, truth))
                    rows.append({"input": stress, "right_means": name, "method": method, "calls": len(truth),
                                 "use_8bit_pct": round(100 * sum(chosen) / len(truth), 2),
                                 "precision_pct": round(100 * hit / sum(chosen), 2) if any(chosen) else "",
                                 "recall_pct": round(100 * hit / sum(truth), 2) if any(truth) else ""})
    with (g.OUT / "precision-recall.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\n| " + " | ".join(rows[0]) + " |\n" + "|---" * len(rows[0]) + "|")
    for row in rows:
        print("| " + " | ".join(map(str, row.values())) + " |")


if __name__ == "__main__":
    main()
