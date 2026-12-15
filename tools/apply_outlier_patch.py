#!/usr/bin/env python3
"""Outlier test for the full model: the SAME outlier channels are applied in every mode
(including 32-bit), so differences between modes are rounding only.
Run from the repo root:  python3 tools/apply_outlier_patch.py
Nothing is changed unless every expected piece of text is found."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "llm/inspector.cpp"

EDITS = [
(r'''std::string stress_case = "clean";''',
 r'''std::string stress_case = "clean";
// Forward the stressed result in every mode (not only the 8-bit path).
bool stress_forward = false;
// Scale used by stress case "outlier".
float outlier_scale = 4.0f;'''),

(r'''if (stress_case == "mixed") value *= (at % 8 < 2 ? 6.0f : .5f);''',
 r'''if (stress_case == "mixed") value *= (at % 8 < 2 ? 6.0f : .5f);
                // Fixed outlier channels (like the large channels real models have): 1 in 64 scaled up.
                if (stress_case == "outlier" && at % 64 == 3) value *= outlier_scale;'''),

(r'''out[row] = source == x ? reference : dot32(source, scratch.data(), state.width);''',
 r'''out[row] = (source == x || stress_forward) ? reference : dot32(source, scratch.data(), state.width);'''),

(r'''    force_ineligible = std::getenv("NM_FORCE_INELIGIBLE") != nullptr;''',
 r'''    force_ineligible = std::getenv("NM_FORCE_INELIGIBLE") != nullptr;
    stress_forward = std::getenv("NM_STRESS_FORWARD") != nullptr;
    if (const char * scale = std::getenv("NM_OUTLIER_SCALE")) outlier_scale = std::stof(scale);'''),
]

def main():
    text = PATH.read_text(encoding="utf-8")
    problems = []
    for old, new in EDITS:
        if new in text:
            continue
        if text.count(old) != 1:
            problems.append(f"expected text found {text.count(old)} times: {old[:70]}")
            continue
        text = text.replace(old, new, 1)
    if problems:
        print("NOTHING CHANGED. Problems:\n  " + "\n  ".join(problems))
        sys.exit(1)
    PATH.write_text(text, encoding="utf-8")
    print("patched llm/inspector.cpp. Next: replace tools/final.py, then just build --model qwen3-0.6b")

if __name__ == "__main__":
    main()
