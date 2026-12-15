# Score-based inspector: summary (Qwen3-0.6B, all 28 layers adaptive)

Branch: `score-tuning`. Model: Qwen3-0.6B, 4-bit weights, 28 layers adaptive = 56 switching places
(the FFN gate and up projections of every layer). Idle CPU, 8 threads, one machine.

## What was done

The inspector chooses, for every generated word and at every switching place, between 8-bit and
32-bit input precision. The previous version decided with two hand-set limits. This work replaces
them with one score for each option:

    score = speed x (1 - error)^k

- The 8-bit error is predicted from the **input rounding loss** (how much rounding to 8-bit changes
  the input). The 32-bit path has error 0.
- A practice run (calibration) learns the error line for every place and chooses `k` as the fastest
  value that stays above an accuracy target of 0.99.
- No separate safety rule is used: the speed-accuracy trade-off is inside the score.

## Five inspector types

All five use the same score decision. They differ only in how the checks are organised
(inspector time per layer per word, microseconds):

| Inspector | How it works | 8-bit available | 8-bit unavailable |
|---|---|---|---|
| unified | one block, every check every time | 5.80 | 5.79 |
| eager | a root calls separate stages, all always run | 5.99 | 5.95 |
| selective | the same hierarchy, stops early when 8-bit is unavailable | 6.04 | 0.43 |
| **optimized** | one flat function that stops early | **5.84** | **0.26** |
| cached | selective plus a remembered eligibility answer | 6.00 | 0.64 |

Whole-model speed is the same for all five (19.2 to 19.3 tokens/s when 8-bit is available).

## Why "optimized" was chosen

- It costs the same as the simplest design when 8-bit is available.
- It is about 95% cheaper than unified when 8-bit is unavailable, because it stops before
  measuring the input.
- It is a single flat function. The hierarchical designs cost 3 to 4% more per call, and the cache
  was used 99% of the time but never saved time.
- The structure has almost no effect on whole-model speed (about 0.01% of the time per word, below
  the measurement noise), so the simplest effective design is the right choice.

## Results of the score-based inspector (optimized structure, k = 12)

| Measure | Result |
|---|---|
| Speed vs the original BF16 model | 2.57x (95% CI 2.52 to 2.62) |
| Speed vs 32-bit inputs | 1.074x (95% CI 1.061 to 1.091) |
| Perplexity | 24.634, against 24.615 for 32-bit inputs (original BF16 model: 22.575) |
| Share of calls that use 8-bit | 48% |
| Hand-set safety limits | none |
| Error prediction, correlation on held-out prompts | 0.916 (0.969 when peak-to-RMS is added; replay only, not deployed) |

The perplexity increase over the original model (about 9%) comes from the 4-bit weights; the
adaptive input precision adds no measurable change.

### Decision quality on held-out prompts

Positive = the inspector chose 8-bit. "Best" = the score computed with the real error also picks
8-bit.

| Inputs | Precision | Recall | False-positive rate |
|---|---|---|---|
| normal | 98.6% | 73.8% | 1.2% |
| spiky | 98.4% | 99.1% | 0.6% |
| mixed | 93.9% | 95.3% | 13.2% |

When the inspector chooses 8-bit it is right 94 to 99% of the time, and it finds 74 to 99% of the
worthwhile cases.

## Limitations

- Precision and recall use the score's own formula as the standard, which is partly circular; they
  check the error prediction more than the criterion itself.
- Against a fixed 3% error budget, 16% of the 8-bit choices on normal prompts exceed 3% error.
- One model, one machine, an idle CPU. Perplexity is measured on 2,048 tokens with no confidence
  interval, and perplexity is not task accuracy.
- The accuracy target (0.99) and the form of the score are design choices.
- An outlier test (the same outlier channels in every mode) did not separate the methods: at scale 4
  every mode was within 0.4% of 32-bit, and at scale 8 the model itself broke.
- Results for the 4B model were measured before a thread fix (the inspector used to decide from a
  quarter of the input) and are not final.

## Note on the earlier rule-based inspector

On the same full-model test the earlier rule-based inspector was about 5% faster (21.57 against
20.55 tokens/s) at the same perplexity, and used 8-bit more often (76% against 48%). The score
removes the hand-set limits and exposes the speed-accuracy trade-off through `k`; it is a more
principled design, not a faster one, on this model.

## Where the numbers come from

`docs/final-results-0.6b.txt`, `docs/inspector-results.md`, `docs/confusion-0.6b.txt`,
`docs/predictors-0.6b.txt`.
