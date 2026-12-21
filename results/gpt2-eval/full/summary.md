# GPT-2 small, FULL run
Threads 8. k = 16. Best static = fp32. First 256 tokens of each text are context only. spike/mixed/outlier are artificial changes to the FFN inputs.

| input | mode | tokens | perplexity | 8-bit use % | inspector us | memory MiB |
|---|---|---|---|---|---|---|
| wikitext | original | 285964 | 25.4454 |  |  | 346 |
| wikitext | static-fp32 | 285964 | 41.5641 | 0.0 |  | 192 |
| wikitext | static-a8 | 285964 | 41.5899 | 100.0 |  | 192 |
| wikitext | scored | 285964 | 41.6 | 99.9 | 4.753 | 192 |
| code | original | 56563 | 10.7878 |  |  | 313 |
| code | static-fp32 | 56563 | 12.5152 | 0.0 |  | 167 |
| code | static-a8 | 56563 | 12.5401 | 100.0 |  | 167 |
| code | scored | 56563 | 12.5383 | 99.9 | 4.801 | 167 |
| random-chars | original | 15373 | 241.6174 |  |  | 311 |
| random-chars | static-fp32 | 15373 | 454.3188 | 0.0 |  | 165 |
| random-chars | static-a8 | 15373 | 454.5872 | 100.0 |  | 165 |
| random-chars | scored | 15373 | 454.5689 | 99.7 | 4.793 | 165 |
| wikitext+outlier | static-fp32 | 285964 | 78.053 | 0.0 |  | 192 |
| wikitext+outlier | static-a8 | 285964 | 78.2601 | 100.0 |  | 192 |
| wikitext+outlier | scored | 285964 | 78.3058 | 99.9 | 7.486 | 193 |

| mode | tokens/s (median of sessions, clean prompts) |
|---|---|
| static-a8 | 93.02 |
| original | 50.64 |
| static-fp32 | 82.95 |
| scored | 91.62 |
