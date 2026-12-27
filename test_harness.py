"""Harness tests with a fake model: no Ollama, weights or network needed."""
import json
import tempfile
import unittest
from pathlib import Path

import evaluate
import regress


def reply(label):
    return json.dumps({"label": label})


def fake_chat(answers):
    """answers maps (system prompt, ticket) to raw content; default is billing."""
    def chat(body, endpoint):
        chat.body = body
        key = (body["messages"][0]["content"], body["messages"][1]["content"])
        return {"message": {"content": answers.get(key, reply("billing"))}, "prompt_eval_count": 9, "eval_count": 4}
    return chat


def report_for(outcomes, cases=None):
    """Build a run report where each version answers from a list of labels."""
    cases = cases or [{"id": f"c{i}", "text": f"t{i}", "label": "billing", "challenge": "a" if i < 5 else "b"}
                      for i in range(10)]
    versions = {}
    for name, labels in outcomes.items():
        answers = iter(labels)
        versions[name] = evaluate.evaluate(lambda _: next(answers), cases)
    return {"mode": "llm", "splits": {"holdout": {"cases_sha256": evaluate.cases_digest(cases), "versions": versions}}}


class OutputValidationTests(unittest.TestCase):
    def test_accepts_and_normalises(self):
        self.assertEqual(evaluate.parse_output(reply("billing")), ("billing", True))
        self.assertEqual(evaluate.parse_output(reply(" Billing ")), ("billing", False))

    def test_rejects_bad_output(self):
        for raw in ("", "billing", "[]", "{}", '{"label": 1}', reply("refunds"),
                    '{"label": "billing", "why": "x"}', None):
            with self.subTest(raw=raw), self.assertRaises(evaluate.InvalidOutput):
                evaluate.parse_output(raw)

    def test_invalid_output_is_counted_separately_from_errors(self):
        result = evaluate.evaluate(lambda _: {"raw": "nope"}, [["q", "billing"]])
        self.assertEqual((result["invalid_outputs"], result["errors"], result["accuracy"]), (1, 0, 0))
        self.assertEqual(result["confusion"]["billing"], {"invalid_or_error": 1})


class CaseSetTests(unittest.TestCase):
    def test_splits_are_labelled_unique_and_disjoint(self):
        everything = []
        for split, name in evaluate.SPLITS.items():
            cases = evaluate.load_cases(evaluate.ROOT / name)
            self.assertGreaterEqual(len(cases), 30, split)
            self.assertEqual({c["label"] for c in cases}, evaluate.LABELS)
            everything += [c["text"].strip().lower() for c in cases]
        self.assertEqual(len(everything), len(set(everything)))

    def test_bad_case_files_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            for bad in ([], [["a", "nope"]], [["", "billing"]], [["a", "billing"], ["a", "account"]], [{"id": "x"}], {},
                        [["a", ["billing"]]], [{"id": [1], "text": "a", "label": "billing", "challenge": "c"}]):
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    evaluate.load_cases(path)

    def test_three_prompt_versions_are_distinct(self):
        self.assertEqual(sorted(evaluate.PROMPTS), ["v1", "v2", "v3"])
        self.assertEqual(len(set(evaluate.PROMPTS.values())), 3)


class RunnerTests(unittest.TestCase):
    def test_model_run_records_metrics_repeats_and_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            events = Path(directory) / "events.jsonl"
            chat = fake_chat({})
            report = evaluate.run("llm", ["v1"], ["dev"], repeats=2, chat=chat, events_path=events, model="fake")
            outcome = report["splits"]["dev"]["versions"]["v1"]
            self.assertEqual(outcome["unstable_cases"], [])
            self.assertAlmostEqual(outcome["per_label"]["billing"]["recall"], 1.0)
            self.assertEqual(outcome["cases"][0]["input_tokens"], 9)
            self.assertEqual(chat.body["options"]["num_ctx"], 4096)
            lines = events.read_text().splitlines()
            self.assertEqual(len(lines), 2 * outcome["n"])
            event = json.loads(lines[0])
            self.assertEqual((event["project"], event["status"], event["token_basis"]),
                             ("04-prompt-eval", "ok", "measured"))
            self.assertNotIn(outcome["cases"][0]["question"], lines[0])

    def test_transport_failure_is_recorded_not_raised(self):
        def down(body, endpoint):
            raise TimeoutError()
        with tempfile.TemporaryDirectory() as directory:
            events = Path(directory) / "events.jsonl"
            report = evaluate.run("llm", ["v2"], ["smoke"], chat=down, events_path=events)
            outcome = report["splits"]["smoke"]["versions"]["v2"]
            self.assertEqual((outcome["errors"], outcome["correct"]), (30, 0))
            self.assertEqual(json.loads(events.read_text().splitlines()[0])["error_type"], "TimeoutError")

    def test_rules_mode_is_labelled_a_fixture(self):
        self.assertIn("TEST FIXTURE", evaluate.run("rules", ["v1"], ["smoke"])["warning"])


class RegressionGateTests(unittest.TestCase):
    good = ["billing"] * 10

    def check(self, candidate, **thresholds):
        report = report_for({"base": self.good, "cand": candidate})
        return regress.compare(report, "base", report, "cand", "holdout", **thresholds)

    def test_no_change_passes(self):
        result = self.check(self.good)
        self.assertFalse(result["regression"])
        self.assertEqual(result["mcnemar_exact_p"], 1.0)

    def test_drop_fails_and_lists_broken_cases(self):
        result = self.check(["account"] * 2 + ["billing"] * 8)
        self.assertTrue(result["regression"])
        self.assertEqual([r["case"] for r in result["newly_failing"]], ["c0", "c1"])

    def test_category_drop_fails_even_if_overall_is_unchanged(self):
        base = ["account", "account"] + ["billing"] * 8
        cand = ["billing"] * 5 + ["account", "account"] + ["billing"] * 3
        report = report_for({"base": base, "cand": cand})
        result = regress.compare(report, "base", report, "cand", "holdout")
        self.assertEqual(result["delta"], 0)
        self.assertTrue(result["regression"])
        self.assertIn("category b", result["reasons"][0])

    def test_thresholds_allow_a_tolerated_drop(self):
        result = self.check(["account"] + ["billing"] * 9, max_accuracy_drop=0.1, max_category_drop=0.2)
        self.assertFalse(result["regression"])

    def test_different_cases_are_not_compared(self):
        other = [{"id": "z", "text": "z", "label": "billing", "challenge": "a"}]
        with self.assertRaises(regress.Incomparable):
            regress.compare(report_for({"v": self.good}), "v", report_for({"v": ["billing"]}, other), "v", "holdout")

    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            path, out = Path(directory) / "run.json", Path(directory) / "cmp.json"
            path.write_text(json.dumps(report_for({"base": self.good, "bad": ["account"] * 10})))
            common = ["--results", str(path), "--baseline", "base"]
            self.assertEqual(regress.main(common + ["--candidate", "base"]), 0)
            self.assertEqual(regress.main(common + ["--candidate", "bad", "--output", str(out)]), 1)
            self.assertTrue(json.loads(out.read_text())["regression"])
            self.assertEqual(regress.main(common + ["--candidate", "missing"]), 2)
            self.assertEqual(regress.main(["--baseline", "a", "--candidate", "b"]), 2)

    def test_unusable_input_exits_2_not_1(self):
        good = report_for({"v": self.good})
        renamed = json.loads(json.dumps(good))
        renamed["splits"]["holdout"]["versions"]["v"]["per_challenge"] = {}
        with tempfile.TemporaryDirectory() as directory:
            path, other = Path(directory) / "run.json", Path(directory) / "other.json"
            path.write_text(json.dumps(good))
            common = ["--baseline", "v", "--candidate", "v", "--baseline-results", str(path), "--candidate-results"]
            for bad in ([], {}, {"mode": "llm", "splits": {"holdout": []}}, renamed):
                other.write_text(json.dumps(bad))
                with self.subTest(bad=str(bad)[:60]):
                    self.assertEqual(regress.main(common + [str(other)]), 2)
            for threshold in ("nan", "-0.1", "2"):
                with self.subTest(threshold=threshold):
                    self.assertEqual(regress.main(common + [str(path), "--max-accuracy-drop", threshold]), 2)

    def test_mcnemar(self):
        self.assertAlmostEqual(regress.mcnemar_p(5, 0), 0.0625)
        self.assertEqual(regress.mcnemar_p(3, 3), 1.0)


class CommittedResultsTests(unittest.TestCase):
    """The published real-model numbers must be internally consistent with the shipped case files."""

    def test_results_match_case_files_and_recompute(self):
        path = evaluate.ROOT / "results" / "qwen3_4b.json"
        if not path.exists():
            self.skipTest("no committed model results")
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["mode"], "llm")
        self.assertEqual(report["prompts"], evaluate.PROMPTS)
        for split, entry in report["splits"].items():
            cases = evaluate.load_cases(evaluate.ROOT / evaluate.SPLITS[split])
            self.assertEqual(entry["cases_sha256"], evaluate.cases_digest(cases))
            for version, outcome in entry["versions"].items():
                with self.subTest(split=split, version=version):
                    for row, case in zip(outcome["cases"], cases):
                        try:
                            actual = evaluate.parse_output(row["raw"])[0]
                        except evaluate.InvalidOutput:
                            actual = None
                        self.assertEqual(row["pass"], actual == case["label"])
                    self.assertEqual(outcome["correct"], sum(r["pass"] for r in outcome["cases"]))


if __name__ == "__main__":
    unittest.main()
