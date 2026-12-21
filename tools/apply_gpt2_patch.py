#!/usr/bin/env python3
"""Add GPT-2 (one FFN projection per layer) and a full-corpus scoring task. Run once from anywhere."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
pending = {}


def swap(name, old, new, count=1):
    text = pending.get(name) or (ROOT / name).read_text(encoding="utf-8")
    if text.count(old) != count:
        raise SystemExit(f"{name}: expected {count} match(es) for {old!r}. Nothing was changed.")
    pending[name] = text.replace(old, new)


F = "llm/inspector.cpp"
swap(F, "!compatible(gate, input)) {", "(gate && !compatible(gate, input))) {")
swap(F, "    state->width = input->ne[0];\n", "    state->width = input->ne[0];\n    state->projections = gate ? 2 : 1;\n")
swap(F, "    gate_output = ggml_custom_4d(", "    if (gate) gate_output = ggml_custom_4d(")
swap(F, "state->invoked[0] && state->invoked[1]) ++found;",
        "state->invoked[0] && (state->projections == 1 || state->invoked[1])) ++found;")
swap(F, "        for (int p = 0; p < 2; ++p) {\n            double reference = 0",
        "        for (int p = 0; p < state->projections; ++p) {\n            double reference = 0")
swap(F, "combined.us * .5, state->decide_us * .5,",
        "combined.us / state->projections, state->decide_us / state->projections,")
swap(F, "struct Layer {\n", "struct Layer {\n    int projections = 2;\n")

F = "llm/runner.cpp"
swap(F, "result.size() != layers.size() * 2)", "result.size() != layers.size() * 2 && result.size() != layers.size())", 2)
swap(F, '        if (request.task == "corpus") {', '''        if (request.task == "corpus_full") {
            // Overlapping windows: every token after the first `prefix` tokens is scored exactly once.
            request.task = "score";
            const auto corpus_id = request.id;
            const int total = tokens.size(), prefix = request.prefix, step = request.count;
            for (int start = 0, win = 0; start + prefix + 1 < total; start += step, ++win) {
                request.id = corpus_id + "-" + std::to_string(win);
                request.count = std::min(step, total - start - prefix - 1);
                const auto first = tokens.begin() + start;
                execute(request, {first, first + prefix + request.count + 1}, ctx, vocab, cpus, layers);
                std::fflush(stdout);
            }
        } else if (request.task == "corpus") {''')

F = "tools/llm_assets.py"
swap(F, """    if (n_tokens == 1 && type_gate == LLM_FFN_PAR && type_op == LLM_FFN_SILU &&
            !up_b && !gate_b && !act_scales && (!loras || loras->empty())) {""",
        """    const bool nm_swiglu = gate && !up_b && !gate_b && type_gate == LLM_FFN_PAR && type_op == LLM_FFN_SILU;
    const bool nm_gpt2 = !gate && type_op == LLM_FFN_GELU;  // GPT-2: the up bias is added afterwards
    if (n_tokens == 1 && (nm_swiglu || nm_gpt2) && !act_scales && (!loras || loras->empty())) {""")
swap(F, '(config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"]) !=',
        '''((config["n_embd"], config.get("n_inner") or 4 * config["n_embd"], config["n_layer"])
             if "n_embd" in config else
             (config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"])) !=''')

catalog = json.loads((ROOT / "configs/llm-models.json").read_text(encoding="utf-8"))
catalog["models"]["gpt2"] = {
    "repo": "openai-community/gpt2", "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "architecture": "GPT2LMHeadModel", "gguf_architecture": "gpt2",
    "hidden": 768, "intermediate": 3072, "layers": 12, "projections": list(range(12)),
    "tokenizer": ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]}
pending["configs/llm-models.json"] = json.dumps(catalog, indent=2) + "\n"

for name, text in pending.items():
    (ROOT / name).write_text(text, encoding="utf-8")
    print("patched", name)
print("Done. Next: just build --model gpt2")
