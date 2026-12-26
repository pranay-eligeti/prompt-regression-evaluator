# Prompt regression evaluation

Thirty authored support ticket cases, a stable gold label per ticket, two prompt variants, strict exact-match accuracy, output-format checks, per-case errors and timings.

```mermaid
flowchart LR
 Cases --> Runner --> Model
 Model --> Assertions --> JSONReport
```

Run offline with `python evaluate.py` and `python -m unittest -v`. The offline rule classifiers exercise evaluation mechanics, NOT real prompt effectiveness. Actual prompts are used only when running `python evaluate.py --mode llm --model YOUR_LOCAL_MODEL` against an installed Ollama-compatible service (override endpoint if needed). A fixed dataset enables regression checks but is not a held-out generalization benchmark.

30-second demo: run evaluation, show the two accuracy scores, open `runs/evaluation.json` and inspect a failed case. Cost: offline rules have $0 inference API cost; real model downloads and local compute cost are not measured. No fabricated real inference result.
