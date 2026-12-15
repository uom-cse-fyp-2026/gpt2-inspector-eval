#!/usr/bin/env python3
"""Under stress, fill the stressed copy of the input even when the inspector skipped the measurement
(the 32-bit path reads that copy). Run from the repo root:  python3 tools/apply_stress_fix.py
Nothing is changed unless every expected piece of text is found."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "llm/inspector.cpp"

EDITS = [
(r'''    bool chosen[2] = {false, false};
    const auto extract = [&]() {''',
 r'''    bool chosen[2] = {false, false};
    bool extracted = false;
    const auto extract = [&]() {
    extracted = true;'''),

(r'''        run_inspector(state, hardware, result, extract, chosen);
    } else {''',
 r'''        run_inspector(state, hardware, result, extract, chosen);
        // Under stress the 32-bit path reads the stressed copy, so fill it even if the inspector skipped.
        if (stress_case != "clean" && !extracted) extract();
    } else {'''),
]

def main():
    text = PATH.read_text(encoding="utf-8")
    problems = []
    for old, new in EDITS:
        if new in text:
            continue
        if text.count(old) != 1:
            problems.append(f"expected text found {text.count(old)} times: {old.splitlines()[0][:70]}")
            continue
        text = text.replace(old, new, 1)
    if problems:
        print("NOTHING CHANGED. Problems:\n  " + "\n  ".join(problems))
        sys.exit(1)
    PATH.write_text(text, encoding="utf-8")
    print("patched llm/inspector.cpp. Next: just build --model qwen3-0.6b")

if __name__ == "__main__":
    main()
