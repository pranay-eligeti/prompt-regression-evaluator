import json
import unittest
from evaluate import ROOT, LABELS, evaluate, offline

class EvalTests(unittest.TestCase):
    def test_cases(self):
        cases=json.loads((ROOT/"cases.json").read_text())
        self.assertEqual(len(cases),30)
        self.assertEqual(len({q for q,_ in cases}),30)
        self.assertEqual({g for _,g in cases},LABELS)
        self.assertEqual(len(evaluate(lambda q:offline(q,"v2"),cases)["cases"]),30)

    def test_wrong_and_invalid(self):
        r=evaluate(lambda q:"nonsense",[["question","billing"]])
        self.assertEqual(r["accuracy"],0)
        self.assertFalse(r["cases"][0]["valid_label"])

    def test_error(self):
        def fail(_):
            raise TimeoutError()
        self.assertEqual(evaluate(fail,[["q","account"]])["cases"][0]["error"],"TimeoutError")

if __name__=="__main__":
    unittest.main()
