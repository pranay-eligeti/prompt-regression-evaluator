"""Compare a candidate prompt run against a baseline run.

Exit codes: 0 no regression, 1 regression, 2 the comparison is not valid (different cases,
missing version, or model errors in either run).
"""
import argparse
import json
import math
from pathlib import Path


class Incomparable(ValueError):
    pass


def mcnemar_p(fixed, broken):
    """Exact two-sided McNemar test on the discordant pairs."""
    total = fixed + broken
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, i) for i in range(min(fixed, broken) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def select(report, split, version):
    try:
        entry = report["splits"][split]
        return entry["cases_sha256"], entry["versions"][version]
    except (KeyError, TypeError) as exc:
        raise Incomparable(f"No results for split {split!r} version {version!r}") from exc


def compare(baseline_report, baseline_version, candidate_report, candidate_version, split,
            max_accuracy_drop=0.0, max_category_drop=0.2):
    for name, value in (("max_accuracy_drop", max_accuracy_drop), ("max_category_drop", max_category_drop)):
        if not 0 <= value <= 1:  # also rejects NaN, which would make every comparison pass
            raise Incomparable(f"{name} must be between 0 and 1")
    if baseline_report.get("mode") != candidate_report.get("mode"):
        raise Incomparable("Runs use different modes (fixture vs model)")
    base_digest, base = select(baseline_report, split, baseline_version)
    cand_digest, cand = select(candidate_report, split, candidate_version)
    if base_digest != cand_digest:
        raise Incomparable("The two runs were scored on different case sets")
    if base["errors"] or cand["errors"]:
        raise Incomparable("A run contains model errors; re-run before judging it")

    base_pass = {r["case"]: r for r in base["cases"]}
    cand_pass = {r["case"]: r for r in cand["cases"]}
    if set(base_pass) != set(cand_pass) or set(base["per_challenge"]) != set(cand["per_challenge"]):
        raise Incomparable("The two runs do not contain the same cases and categories")
    newly_failing = [{"case": i, "challenge": r["challenge"], "expected": r["expected"], "actual": r["actual"]}
                     for i, r in cand_pass.items() if base_pass[i]["pass"] and not r["pass"]]
    newly_passing = [i for i, r in cand_pass.items() if r["pass"] and not base_pass[i]["pass"]]
    categories = {}
    for name, before in base["per_challenge"].items():
        after = cand["per_challenge"][name]
        categories[name] = {"n": before["n"], "baseline": before["accuracy"], "candidate": after["accuracy"],
                            "delta": round(after["accuracy"] - before["accuracy"], 4)}

    delta = (cand["correct"] - base["correct"]) / base["n"]
    reasons = []
    if delta < -max_accuracy_drop - 1e-9:
        reasons.append(f"overall accuracy fell by {-delta:.3f} (allowed {max_accuracy_drop:.3f})")
    for name, row in categories.items():
        if row["delta"] < -max_category_drop - 1e-9:
            reasons.append(f"category {name} fell by {-row['delta']:.3f} (allowed {max_category_drop:.3f})")
    if cand["invalid_outputs"] > base["invalid_outputs"]:
        reasons.append(f"invalid outputs rose from {base['invalid_outputs']} to {cand['invalid_outputs']}")

    return {
        "split": split, "mode": baseline_report.get("mode"), "model": candidate_report.get("model"),
        "baseline": baseline_version, "candidate": candidate_version,
        "thresholds": {"max_accuracy_drop": max_accuracy_drop, "max_category_drop": max_category_drop},
        "n": base["n"],
        "baseline_accuracy": round(base["accuracy"], 4), "candidate_accuracy": round(cand["accuracy"], 4),
        "delta": round(delta, 4),
        "newly_passing": newly_passing, "newly_failing": newly_failing,
        "mcnemar_exact_p": round(mcnemar_p(len(newly_passing), len(newly_failing)), 4),
        "latency_p50_ms": {"baseline": base["latency_ms"]["p50"], "candidate": cand["latency_ms"]["p50"]},
        "per_challenge": categories,
        "regression": bool(reasons), "reasons": reasons,
    }


def render(result):
    lines = [
        f"{result['baseline']} (baseline) -> {result['candidate']} (candidate), split={result['split']}, n={result['n']}",
        f"accuracy {result['baseline_accuracy']:.3f} -> {result['candidate_accuracy']:.3f} "
        f"(delta {result['delta']:+.3f}); fixed {len(result['newly_passing'])}, broke {len(result['newly_failing'])}, "
        f"McNemar exact p={result['mcnemar_exact_p']}",
    ]
    for name, row in result["per_challenge"].items():
        lines.append(f"  {name:<17} n={row['n']:<3} {row['baseline']:.2f} -> {row['candidate']:.2f}")
    for row in result["newly_failing"]:
        lines.append(f"  broke {row['case']}: expected {row['expected']}, got {row['actual']}")
    lines.append("REGRESSION: " + "; ".join(result["reasons"]) if result["regression"] else "PASS: no regression")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", help="run file containing both versions")
    parser.add_argument("--baseline-results", help="run file for the baseline (default: --results)")
    parser.add_argument("--candidate-results", help="run file for the candidate (default: --results)")
    parser.add_argument("--baseline", required=True, help="baseline prompt version")
    parser.add_argument("--candidate", required=True, help="candidate prompt version")
    parser.add_argument("--split", default="holdout")
    parser.add_argument("--max-accuracy-drop", type=float, default=0.0)
    parser.add_argument("--max-category-drop", type=float, default=0.2)
    parser.add_argument("--output", help="write the comparison as JSON")
    args = parser.parse_args(argv)
    try:
        paths = [args.baseline_results or args.results, args.candidate_results or args.results]
        if not all(paths):
            raise Incomparable("Give --results, or both --baseline-results and --candidate-results")
        base, cand = (json.loads(Path(p).read_text(encoding="utf-8")) for p in paths)
        result = compare(base, args.baseline, cand, args.candidate, args.split,
                         args.max_accuracy_drop, args.max_category_drop)
    except (OSError, ValueError) as exc:
        print(f"CANNOT COMPARE: {exc}")
        return 2
    except (KeyError, TypeError, AttributeError, ZeroDivisionError) as exc:
        # A crash would exit 1, which CI would read as "regression".
        print(f"CANNOT COMPARE: malformed results file ({type(exc).__name__}: {exc})")
        return 2
    print(render(result))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 1 if result["regression"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
