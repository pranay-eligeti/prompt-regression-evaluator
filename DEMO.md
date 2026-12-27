# 30-second demo

Uses the committed real-model run, so no model needs to be running.

| Time | Command | What to say |
|---|---|---|
| 0-10 s | `python regress.py --results results/qwen3_4b.json --baseline v2 --candidate v3` | "Candidate against baseline on the holdout split: per-category accuracy, which tickets were fixed or broken, and a significance test." |
| 10-20 s | `python regress.py --results results/qwen3_4b.json --baseline v3 --candidate v1; echo "exit $?"` | "Shortening the prompt is caught as a regression and the command exits 1, so CI can block it." |
| 20-30 s | Open `prompts/v3.txt` and a case in `cases/holdout.json` | "Prompts and cases are versioned files; a report refuses to compare runs over different cases." |

Live run (needs Ollama with `qwen3:4b`, several minutes): `python evaluate.py --mode llm --output runs/live.json`
