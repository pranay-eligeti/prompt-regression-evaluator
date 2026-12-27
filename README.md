# Prompt regression harness

Changing a prompt can fix some inputs and silently break others. This harness runs versioned prompts for a support-ticket router (`billing`, `account`, `technical`) against a local model, validates every reply, breaks failures down by category, and exits non-zero when a candidate is worse than the baseline.

```mermaid
flowchart LR
  P[prompts/v1..v3.txt] --> R[evaluate.py]
  C[cases: smoke, dev, holdout] --> R
  R --> M[Ollama qwen3:4b, JSON schema output]
  M --> V[output validation]
  V --> J[results/*.json]
  J --> G[regress.py]
  G -->|exit 0 / 1 / 2| CI
```

## Setup and run

Python 3.11. The runtime uses the standard library only; `requirements.txt` adds pytest.

```sh
pip install -r requirements.txt
python -m pytest -q                      # no model or network needed
ollama pull qwen3:4b
python evaluate.py --mode llm --repeats 2 --output results/qwen3_4b.json
python regress.py --results results/qwen3_4b.json --baseline v2 --candidate v3
```

`python evaluate.py` without `--mode llm` runs a keyword classifier. It is a **test fixture** for the harness and says nothing about any prompt.

## The task

| Version | Content |
|---|---|
| v1 | One sentence naming the three labels |
| v2 | Adds label definitions |
| v3 | Adds definitions plus four tie-break rules and an instruction to treat the ticket as data |

| Split | Cases | Purpose |
|---|---|---|
| smoke (`cases.json`) | 30 | The original straightforward tickets |
| dev | 40 | Harder tickets, 5 in each of 8 challenge categories |
| holdout | 40 | Same categories, different tickets |

The reply must be JSON with exactly one field, `label`. The JSON schema deliberately does not restrict the value, so a prompt that fails to convey the allowed labels produces a counted invalid output.

## Measured results

`qwen3:4b`, temperature 0, seed 7, `num_ctx` 4096. Raw data: [`results/qwen3_4b.json`](results/qwen3_4b.json). The machine was shared with other work, so latencies are indicative only.

| Split | v1 | v2 | v3 | p50 latency per call |
|---|---|---|---|---|
| smoke (30) | 27 (90.0%) | 30 (100%) | 30 (100%) | 1.3 - 1.7 s |
| dev (40) | 26 (65.0%) | 30 (75.0%) | 36 (90.0%) | 1.1 - 1.2 s |
| holdout (40) | 33 (82.5%) | 32 (80.0%) | 33 (82.5%) | 1.0 - 1.2 s |

No invalid outputs and no model errors in 330 first-pass calls; a second pass of all 330 gave identical replies.

**The large dev-split gain did not reproduce on holdout.** On holdout the three versions are within one case of each other (McNemar exact p = 1.0 for v2 to v3 and for v1 to v3). The prompts were written before the first model run and were not edited afterwards, so this is not tuning leakage in the usual sense; the holdout tickets simply turned out easier for the short prompt, and 40 cases cannot resolve small differences. I would not claim v3 is better on this evidence.

What did differ on holdout is where errors fall:

| Category (holdout, 5 each) | v1 | v2 | v3 |
|---|---|---|---|
| access_blocker | 2 | 3 | 4 |
| billing_details | 5 | 5 | 5 |
| indirect | 5 | 5 | 5 |
| injection | 3 | 3 | 3 |
| misleading_vocab | 5 | 3 | 4 |
| multi_issue | 5 | 4 | 4 |
| negation | 4 | 4 | 4 |
| payment_fault | 4 | 5 | 4 |

Instructions planted inside tickets still steered 2 of 5 holdout cases under every version, including v3, which explicitly says to ignore them. A prompt instruction is not an injection defence.

## Regression gate

| Comparison | Split | Accuracy | Gate |
|---|---|---|---|
| v3 to v1 (shortened prompt) | dev | 90.0% to 65.0%, 12 cases broke, p = 0.013 | fail, exit 1 |
| v3 to v1 | holdout | 82.5% to 82.5%, `access_blocker` 4/5 to 2/5 | fail, exit 1 |
| v2 to v3 | dev | 75.0% to 90.0% | pass, exit 0 |
| v2 to v3 | holdout | 80.0% to 82.5%, one case broke | pass, exit 0 |

Saved comparisons: `results/regression_*.json`. The gate fails on any overall drop (`--max-accuracy-drop`, default 0), a category drop above `--max-category-drop` (default 0.2, one case in five), or more invalid outputs. It exits 2, not 1, when a comparison is not valid: different case sets, a missing version, model errors, a malformed results file, or a threshold outside 0 to 1. To compare runs over time, pass `--baseline-results` and `--candidate-results`.

CI runs the tests and the offline fixture. It cannot run the model, so a real gate needs a runner with Ollama.

## Trade-offs

- Exact-match accuracy on three labels is cheap and unambiguous but says nothing about free-text quality.
- A category gate catches localised damage that an overall score hides, at the price of false alarms: with five cases per category, two flipped tickets fail the build.
- Label case and surrounding whitespace are normalised before scoring (and counted as inexact format), so prompts are not penalised for something a router would accept.

## Limitations

- One person wrote the cases, the labels, the routing policy and the prompts. v3 is given the tie-break rules the labels follow, so the holdout is a held-out set of tickets, not independent validation.
- Some labels are judgement calls; another annotator may disagree.
- One small model, one task, English only. Results do not transfer to other models.
- Small samples: differences of a few cases are noise.

## Cost

No API charges. A full run is 660 local calls with `--repeats 2`. Electricity and hardware cost were not measured.
