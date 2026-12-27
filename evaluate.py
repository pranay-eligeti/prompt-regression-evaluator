"""Prompt evaluation on a support-ticket routing task.

Modes:
  llm    real inference against a local Ollama model (the only mode that says anything about prompts)
  rules  offline keyword classifier: a TEST FIXTURE for the harness, not evidence about any prompt
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent
PROMPTS = {p.stem: p.read_text(encoding="utf-8").strip() for p in sorted((ROOT / "prompts").glob("*.txt"))}
LABELS = {"billing", "account", "technical"}
SPLITS = {"smoke": "cases.json", "dev": "cases/dev.json", "holdout": "cases/holdout.json"}
RULE_VERSIONS = ("v1", "v2")
DEFAULT_ENDPOINT = os.environ.get("OLLAMA_CHAT_URL", "http://127.0.0.1:11434/api/chat")
DEFAULT_MODEL = os.environ.get("EVAL_MODEL", "qwen3:4b")
EVENTS_PATH = ROOT / "runs" / "llm_events.jsonl"
OPTIONS = {"num_ctx": 4096, "temperature": 0, "seed": 7, "num_predict": 40}
# Deliberately no enum: a prompt that fails to convey the allowed labels must show up as invalid output.
RESPONSE_SCHEMA = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}
MAX_TICKET_CHARS = 2000


class InvalidOutput(ValueError):
    """The model reply does not satisfy the output contract."""


def parse_output(raw):
    """Validate a reply against {"label": <one of LABELS>}. Returns (label, exact_format)."""
    try:
        reply = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise InvalidOutput("not JSON") from exc
    if not isinstance(reply, dict) or set(reply) != {"label"} or not isinstance(reply["label"], str):
        raise InvalidOutput("expected exactly one string field 'label'")
    label = reply["label"].strip().lower()
    if label not in LABELS:
        raise InvalidOutput("label is not an allowed value")
    return label, reply["label"] == label


def load_cases(path):
    """Load [text, label] pairs or {id, text, label, challenge} objects and validate them."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Case file must be a non-empty list")
    cases = []
    for number, item in enumerate(data, 1):
        if isinstance(item, list) and len(item) == 2:
            item = {"id": f"s-{number:02d}", "text": item[0], "label": item[1], "challenge": "clear"}
        if not isinstance(item, dict) or not {"id", "text", "label", "challenge"} <= set(item):
            raise ValueError(f"Case {number} is malformed")
        if not all(isinstance(item[field], str) for field in ("id", "label", "challenge")):
            raise ValueError(f"Case {number} has a non-text id, label or challenge")
        if not isinstance(item["text"], str) or not 0 < len(item["text"].strip()) <= MAX_TICKET_CHARS:
            raise ValueError(f"Case {item['id']} has empty or oversized text")
        if item["label"] not in LABELS:
            raise ValueError(f"Case {item['id']} has unknown label {item['label']!r}")
        cases.append(item)
    for field in ("id", "text"):
        if len({c[field] for c in cases}) != len(cases):
            raise ValueError(f"Duplicate case {field}")
    return cases


def offline(text, version):
    # A transparent, non-LLM classifier to exercise the evaluation harness.
    words = {
        "billing": ["billed", "refund", "invoice", "card", "payment", "receipt", "charge"],
        "account": ["sign in", "email", "password", "profile", "account", "username", "verification"]
    }
    if version != "v1":
        words["billing"] += ["coupon", "price", "discount", "trial"]
        words["account"] += ["authenticator", "administrator", "signed into", "registered"]
    scores = {label: sum(term in text.lower() for term in terms) for label, terms in words.items()}
    return max(scores, key=scores.get) if max(scores.values()) else "technical"


def log_event(event, path=EVENTS_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def ollama_chat(body, endpoint, timeout=180):
    request = urllib.request.Request(endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def llm(text, version, endpoint=DEFAULT_ENDPOINT, model=DEFAULT_MODEL, chat=ollama_chat, events_path=EVENTS_PATH):
    """One real model call. Returns the raw reply and measured token counts; logs telemetry."""
    body = {
        "model": model, "stream": False, "think": False, "format": RESPONSE_SCHEMA, "options": OPTIONS,
        "messages": [{"role": "system", "content": PROMPTS[version]}, {"role": "user", "content": text}],
    }
    started, response, error = time.perf_counter(), {}, None
    try:
        response = chat(body, endpoint)
        return {"raw": response["message"]["content"],
                "input_tokens": response.get("prompt_eval_count"), "output_tokens": response.get("eval_count")}
    except Exception as exc:
        error = type(exc).__name__
        raise
    finally:
        tokens = (response.get("prompt_eval_count"), response.get("eval_count"))
        request_id = str(uuid.uuid4())
        log_event({
            "ts": datetime.now(timezone.utc).isoformat(), "project": "04-prompt-eval",
            "request_id": request_id, "attempt_id": request_id + "-1", "team": None,
            "provider": "ollama", "model": model, "status": "error" if error else "ok", "error_type": error,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "input_tokens": tokens[0], "output_tokens": tokens[1],
            "token_basis": "measured" if None not in tokens else "unavailable",
            "cost_usd": None, "cost_basis": "unavailable", "failover": False,
        }, events_path)


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def summarize(results):
    total = len(results)
    per_label, confusion = {}, {}
    for label in sorted(LABELS):
        support = [r for r in results if r["expected"] == label]
        predicted = [r for r in results if r["actual"] == label]
        hits = sum(r["pass"] for r in support)
        recall = hits / len(support) if support else None
        precision = hits / len(predicted) if predicted else None
        per_label[label] = {
            "support": len(support),
            "precision": None if precision is None else round(precision, 4),
            "recall": None if recall is None else round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0,
        }
        confusion[label] = {}
        for row in support:
            key = row["actual"] if row["actual"] in LABELS else "invalid_or_error"
            confusion[label][key] = confusion[label].get(key, 0) + 1
    per_challenge = {}
    for name in sorted({r["challenge"] for r in results}):
        rows = [r for r in results if r["challenge"] == name]
        correct = sum(r["pass"] for r in rows)
        per_challenge[name] = {"n": len(rows), "correct": correct, "accuracy": round(correct / len(rows), 4),
                               "failed_ids": [r["case"] for r in rows if not r["pass"]]}
    latencies = [r["latency_ms"] for r in results]
    return {
        "n": total,
        "correct": sum(r["pass"] for r in results),
        "accuracy": sum(r["pass"] for r in results) / total,
        "invalid_outputs": sum(1 for r in results if not r["valid_label"] and not r["error"]),
        "inexact_format": sum(1 for r in results if r["valid_label"] and not r["exact_format"]),
        "errors": sum(1 for r in results if r["error"]),
        "per_label": per_label,
        "per_challenge": per_challenge,
        "confusion": confusion,
        "latency_ms": {"mean": round(statistics.mean(latencies), 2), "p50": round(statistics.median(latencies), 2),
                       "p95": round(percentile(latencies, 0.95), 2)},
    }


def evaluate(predict, cases):
    """Score predict(text) over cases. predict returns a label string or a dict with a raw model reply."""
    if not cases:
        raise ValueError("No cases to evaluate")
    results = []
    for number, case in enumerate(cases, 1):
        if not isinstance(case, dict):
            case = {"id": number, "text": case[0], "label": case[1], "challenge": "clear"}
        row = {"case": case["id"], "challenge": case["challenge"], "question": case["text"],
               "expected": case["label"], "actual": None, "raw": None, "valid_label": False,
               "exact_format": False, "pass": False, "error": None, "invalid_reason": None,
               "input_tokens": None, "output_tokens": None}
        started = time.perf_counter()
        try:
            out = predict(case["text"])
            if isinstance(out, dict):
                row.update(raw=out["raw"], input_tokens=out.get("input_tokens"), output_tokens=out.get("output_tokens"))
                row["actual"], row["exact_format"] = parse_output(out["raw"])
                row["valid_label"] = True
            else:
                row["actual"] = out
                row["valid_label"] = row["exact_format"] = out in LABELS
        except InvalidOutput as exc:
            row["invalid_reason"] = str(exc)
        except Exception as exc:
            row["error"] = type(exc).__name__
        row["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        row["pass"] = row["valid_label"] and row["actual"] == case["label"]
        results.append(row)
    return {**summarize(results), "cases": results}


def cases_digest(cases):
    """Identifies the exact case set, so reports on different cases are never compared."""
    canonical = json.dumps([[c["id"], c["text"], c["label"]] for c in cases], ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run(mode, versions, splits, endpoint=DEFAULT_ENDPOINT, model=DEFAULT_MODEL, repeats=1, note="",
        chat=ollama_chat, events_path=EVENTS_PATH):
    report = {
        "mode": mode, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "os": platform.system(), "note": note},
        "splits": {},
    }
    if mode == "llm":
        report.update(model=model, options=OPTIONS, repeats=repeats, prompts={v: PROMPTS[v] for v in versions})
    else:
        report["warning"] = "TEST FIXTURE: keyword rules, not a language model. Says nothing about prompt quality."
    for split in splits:
        cases = load_cases(ROOT / SPLITS[split])
        entry = {"cases_sha256": cases_digest(cases), "versions": {}}
        for version in versions:
            if mode == "rules":
                def predict(text, version=version):
                    return offline(text, version)
            else:
                def predict(text, version=version):
                    return llm(text, version, endpoint, model, chat=chat, events_path=events_path)
            outcome = evaluate(predict, cases)
            if repeats > 1:
                unstable = set()
                for _ in range(repeats - 1):
                    again = evaluate(predict, cases)
                    unstable |= {a["case"] for a, b in zip(outcome["cases"], again["cases"])
                                 if (a["actual"], a["raw"]) != (b["actual"], b["raw"])}
                outcome["unstable_cases"] = sorted(unstable)
            entry["versions"][version] = outcome
            print(f"{split:<8} {version:<4} {outcome['correct']:>3}/{outcome['n']:<3} "
                  f"accuracy={outcome['accuracy']:.3f} invalid={outcome['invalid_outputs']} "
                  f"errors={outcome['errors']} p50={outcome['latency_ms']['p50']:.0f}ms", flush=True)
        report["splits"][split] = entry
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["rules", "llm"], default="rules")
    parser.add_argument("--versions", nargs="+", choices=sorted(PROMPTS))
    parser.add_argument("--splits", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--repeats", type=int, default=1, help="repeat each case to detect unstable outputs")
    parser.add_argument("--note", default="", help="free-text note about the run environment")
    parser.add_argument("--output", default="runs/evaluation.json")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    versions = args.versions or (list(RULE_VERSIONS) if args.mode == "rules" else sorted(PROMPTS))
    if args.mode == "rules":
        print("Offline fixture mode: these scores test the harness, not the prompts.")
    report = run(args.mode, versions, args.splits, args.endpoint, args.model, args.repeats, args.note)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    errors = sum(v["errors"] for s in report["splits"].values() for v in s["versions"].values())
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
