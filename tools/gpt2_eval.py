#!/usr/bin/env python3
"""GPT-2 evaluation: original model vs best static input precision vs scored inspector.
  check      build the model files and confirm the hooked paths behave sensibly
  calibrate  learn the error line, choose k and the best static setting (calibration prompts only)
  quick      small run of the whole evaluation, with a time estimate for the full one
  full       complete WikiText-2 test set (resumes: finished parts are skipped)
"""
import argparse, csv, json, math, os, random, statistics, subprocess, sys, tempfile, time
from collections import defaultdict
from pathlib import Path

from llm_assets import BINARY, MODELS, ROOT, locked, DEPS, prepare, source_tree
from llm_experiment import corpus, prompts, request

OUT = ROOT / "results" / "gpt2-eval"
KS = (1, 5, 10, 12, 14, 16, 18, 20, 25, 30, 40, 80, 160)
FLOOR = 0.99
STRESSES = ("clean", "outlier")


def native(mode, model, requests, stress="clean", label=""):
    """Run the C++ program and summarise its output line by line (the full corpus is large)."""
    config = MODELS["gpt2"]
    with tempfile.TemporaryDirectory() as temp:
        inputs, errors = Path(temp) / "requests.tsv", Path(temp) / "errors.log"
        inputs.write_text("".join("\t".join(map(str, r)) + "\n" for r in requests), encoding="ascii")
        command = [BINARY, "--model", model, "--mode", mode, "--requests", inputs,
                   "--threads", THREADS, "--context", 1024, "--stress", stress,
                   "--arch", config["gguf_architecture"], "--width", config["hidden"],
                   "--depth", config["layers"], "--layers", ",".join(map(str, config["projections"]))]
        if mode == "scored":
            command += ["--scored-policy", OUT / "scored-policy.txt"]
        env = {**os.environ, "NM_INSPECTOR": "optimized"}
        if stress != "clean":
            env["NM_STRESS_FORWARD"] = "1"  # every mode sees the same changed input
        out = {"nll": 0.0, "scored": 0, "steps": 0, "us": 0.0, "rss": 0, "calls": 0, "a8": 0,
               "inspector_us": 0.0, "ops": []}
        started, last = time.time(), time.time()
        with errors.open("w") as log:
            process = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE, stderr=log,
                                       text=True, env=env)
            for line in process.stdout:
                kind, *row = line.rstrip("\n").split("\t")
                if kind == "op":
                    out["calls"] += 1
                    out["a8"] += int(row[3])
                    out["inspector_us"] += float(row[8]) + float(row[9])
                    if mode == "probe":
                        out["ops"].append((int(row[1]), int(row[2]), *map(float, row[6:12])))
                elif kind == "result":
                    out["steps"] += int(row[3])
                    out["us"] += float(row[4])
                    out["rss"] = max(out["rss"], int(row[7]))
                    out["scored"] += int(row[9])
                    out["nll"] += float(row[10])
                    if time.time() - last > 60:
                        last = time.time()
                        print(f"    ...{label}: {out['steps']} tokens in {(last - started) / 60:.0f} min", flush=True)
            if process.wait():
                raise RuntimeError("Native run failed:\n" + errors.read_text(errors="replace")[-1500:])
        out["seconds"] = time.time() - started
        return out


def fix_converter():
    """The pinned converter means to skip GPT-2's attention mask buffers but then tries to map them."""
    path = source_tree() / "conversion" / "gpt2.py"
    old = """            yield from super().modify_tensors(data_torch, name, bid)
            return

        if name.endswith"""
    text = path.read_text(encoding="utf-8")
    if old in text:
        path.write_text(text.replace(old, """            return

        if name.endswith"""), encoding="utf-8")


def ppl(result):
    return math.exp(result["nll"] / result["scored"])


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def check(reference, deployment):
    text = corpus(ARGS)[:6000]
    req = [request("check", text, "score", prefix=256, tokens=200)]
    values = {}
    for name, mode, model in (("original (BF16)", "stock", reference), ("4-bit, unchanged", "stock", deployment),
                              ("4-bit, static 32-bit", "fp32", deployment), ("4-bit, static 8-bit", "a8", deployment)):
        values[name] = ppl(native(mode, model, req))
        print(f"{name:24} perplexity {values[name]:.3f}")
    gap = abs(values["4-bit, static 32-bit"] / values["4-bit, unchanged"] - 1)
    print(f"static 32-bit differs from unchanged by {gap:.2%}: " + ("OK" if gap < 0.02 else "CHECK THIS"))


def calibrate(deployment):
    requests = [request(r["id"], r["text"]) for r in prompts()["calibration"]]
    ops = {s: native("probe", deployment, requests, s)["ops"] for s in ("clean", "spike", "mixed")}
    # op = (layer, projection, residual, error, prepare_us, decision_us, a8_us, fp32_us)
    by_point = defaultdict(list)
    for rows in ops.values():
        for op in rows:
            by_point[op[0], op[1]].append(op)
    points = {}
    for point, rows in by_point.items():
        xs, ys = [r[2] for r in rows], [r[3] for r in rows]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sum((x - mx) ** 2 for x in xs) or 1e-12)
        clean = [r for r in ops["clean"] if (r[0], r[1]) == point]
        a8 = statistics.median(r[6] for r in clean)
        fp = statistics.median(r[7] for r in clean)
        inspect = statistics.median(r[4] + r[5] for r in clean)
        points[point] = (slope, my - slope * mx, fp / (a8 + inspect), fp / (fp + inspect), fp / a8)

    everything = [r for rows in ops.values() for r in rows]

    def evaluate(k):
        elapsed = error = 0.0
        for r in everything:
            slope, intercept, fast, slow, _ = points[r[0], r[1]]
            predicted = min(max(slope * r[2] + intercept, 0.0), 1.0)
            if fast * (1 - predicted) ** k > slow:
                elapsed += 1 / fast
                error += r[3]
            else:
                elapsed += 1 / slow
        return len(everything) / elapsed, 1 - error / len(everything)

    table = {k: evaluate(k) for k in KS}
    feasible = [k for k in KS if table[k][1] >= FLOOR]
    k = max(feasible, key=lambda value: table[value][0]) if feasible else KS[-1]
    # Best static: 8-bit only if it meets the same accuracy line and is faster than 32-bit.
    accuracy = 1 - statistics.mean(r[3] for r in everything)
    speedup = statistics.median(p[4] for p in points.values())
    static = "a8" if accuracy >= FLOOR and speedup > 1 else "fp32"
    (OUT / "scored-policy.txt").write_text("".join(
        f"{layer} {proj} {p[0]!r} {p[1]!r} {k} {p[2]!r} {p[3]!r} {p[2]!r} {p[3]!r}\n"
        for (layer, proj), p in sorted(points.items())))
    save(OUT / "calibration.json", {"k": k, "floor": FLOOR, "feasible": bool(feasible), "static": static,
                                    "a8_accuracy": accuracy, "a8_speedup": speedup,
                                    "table": {str(n): v for n, v in table.items()}})
    print(f"k = {k} (accuracy line {FLOOR}, reached: {bool(feasible)})")
    print(f"8-bit on calibration: accuracy {accuracy:.4f}, kernel speed-up {speedup:.2f}x")
    print(f"best static setting = {static}")


def inputs(quick):
    wiki = corpus(ARGS)
    code = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "tools").glob("*.py"))
                     if p.name != "gpt2_eval.py")
    rng = random.Random(4533)
    noise = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789 .,;:()[]{}+-*/=") for _ in range(20000))
    texts = {"wikitext": wiki[:12000] if quick else wiki, "code": code[:12000] if quick else code,
             "random-chars": noise[:6000] if quick else noise}
    cases = [(f"{name}", name, "clean") for name in texts]
    cases += [(f"wikitext+{s}", "wikitext", s) for s in STRESSES[1:]]
    return texts, cases


def evaluate(reference, deployment, quick):
    calibration = json.loads((OUT / "calibration.json").read_text())
    static = calibration["static"]
    folder = OUT / ("quick" if quick else "full")
    folder.mkdir(exist_ok=True)
    texts, cases = inputs(quick)
    rows = []
    for name, source, stress in cases:
        req = [request(source, texts[source], "corpus_full", prefix=256, tokens=767)]
        modes = [("original", "stock", reference)] if stress == "clean" else []
        modes += [("static-fp32", "fp32", deployment), ("static-a8", "a8", deployment), ("scored", "scored", deployment)]
        for label, mode, model in modes:
            path = folder / f"{name}.{label}.json"
            if not path.is_file():
                print(f"running {name} / {label}", flush=True)
                result = native(mode, model, req, stress, f"{name}/{label}")
                result.pop("ops")
                save(path, result)
            r = json.loads(path.read_text())
            rows.append({"input": name, "mode": label, "tokens_scored": r["scored"], "perplexity": round(ppl(r), 4),
                         "use_8bit_pct": round(100 * r["a8"] / r["calls"], 1) if r["calls"] else "",
                         "inspector_us_per_call": round(r["inspector_us"] / r["calls"], 3) if label == "scored" else "",
                         "peak_memory_mib": round(r["rss"] / 2**20), "seconds": round(r["seconds"])})

    print("measuring speed on the evaluation prompts", flush=True)
    samples = random.Random(4533).sample(prompts()["evaluation"], 4 if quick else 12)
    req = [request(r["id"], r["text"], "generate", tokens=64) for r in samples]
    speed = defaultdict(list)
    for session in range(1 if quick else 3):
        order = [("original", "stock", reference), ("static-fp32", "fp32", deployment), ("static-a8", "a8", deployment),
                 ("scored", "scored", deployment)]
        random.Random(session).shuffle(order)
        for label, mode, model in order:
            r = native(mode, model, req)
            speed[label].append(r["steps"] * 1e6 / r["us"])

    with (folder / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"# GPT-2 small, {'QUICK' if quick else 'FULL'} run",
             f"Threads {THREADS}. k = {calibration['k']}. Best static = {static}. First 256 tokens of each "
             "text are context only. spike/mixed/outlier are artificial changes to the FFN inputs.", "",
             "| input | mode | tokens | perplexity | 8-bit use % | inspector us | memory MiB |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['input']} | {r['mode']} | {r['tokens_scored']} | {r['perplexity']} | {r['use_8bit_pct']} "
              f"| {r['inspector_us_per_call']} | {r['peak_memory_mib']} |" for r in rows]
    lines += ["", "| mode | tokens/s (median of sessions, clean prompts) |", "|---|---|"]
    lines += [f"| {label} | {statistics.median(values):.2f} |" for label, values in speed.items()]
    (folder / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if quick:
        # Scale each quick case by the number of characters in the full text.
        full_texts, _ = inputs(False)
        estimate = sum(r["seconds"] * len(full_texts[n.split("+")[0]]) / len(texts[n.split("+")[0]])
                       for r in rows for n in [r["input"]])
        print(f"\nRough estimate for the full run: {estimate / 3600:.1f} hours (plus a few minutes for speed)")


def main():
    global ARGS, THREADS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "calibrate", "quick", "full"))
    parser.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    ARGS = parser.parse_args()
    ARGS.wikitext = None
    THREADS = ARGS.threads
    OUT.mkdir(parents=True, exist_ok=True)
    with locked(DEPS / "llm-run.lock"):
        fix_converter()
        reference, deployment, _ = prepare("gpt2")
        if ARGS.command == "check":
            check(reference, deployment)
        elif ARGS.command == "calibrate":
            calibrate(deployment)
        else:
            evaluate(reference, deployment, ARGS.command == "quick")


if __name__ == "__main__":
    main()
