# Verification

Windows 11, Python 3.11, Ollama with `qwen3:4b`.

- `python -m pytest -q`: 20 passed.
- `python evaluate.py --mode llm --repeats 2`: 660 calls, 0 errors, 0 invalid outputs. Output in `results/qwen3_4b.json`.
- `python regress.py`: saved comparisons in `results/regression_*.json`; exit codes 0 and 1 observed.
- The CI workflow has not run on GitHub yet.

The offline rule classifier (27/30 and 30/30 on the smoke split) is a test fixture, not evidence of prompt quality.
