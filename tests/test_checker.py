import unittest

from learning_layer.checker import failures, run_checks

CASES = [
    {"args": [[1, 2, 3]], "expected": 1},
    {"args": [[]], "expected": None},
]


class TestChecker(unittest.TestCase):
    def test_correct_solution_completes(self):
        out = run_checks(
            "def f(xs):\n    return xs[0] if xs else None\n", "f", CASES
        )
        self.assertEqual((out["status"], out["passed"]), ("completed", 2))

    def test_buggy_solution_reports_structured_failure(self):
        out = run_checks("def f(xs):\n    return xs[0]\n", "f", CASES)
        self.assertEqual(out["status"], "failed")
        fails = failures(out)
        self.assertEqual(len(fails), 1)
        self.assertEqual(fails[0]["exception"], "IndexError")
        self.assertIn("[]", fails[0]["args"])

    def test_syntax_error_is_error_outcome(self):
        out = run_checks("def f(:\n  pass", "f", CASES)
        self.assertEqual(out["status"], "error")
        self.assertIn("SyntaxError", out["error"])

    def test_missing_function_is_error_outcome(self):
        out = run_checks("def g(xs):\n    return None\n", "f", CASES)
        self.assertEqual(out["status"], "error")
        self.assertIn("not defined", out["error"])

    def test_timeout_is_error_outcome(self):
        out = run_checks(
            "def f(xs):\n    while True:\n        pass\n", "f", CASES, timeout=1.0
        )
        self.assertEqual(out["status"], "error")
        self.assertIn("timeout", out["error"])

    def test_bool_int_confusion_is_caught(self):
        out = run_checks("def f(x):\n    return 1\n", "f", [{"args": [1], "expected": True}])
        self.assertEqual(out["status"], "failed")

    def test_stray_prints_do_not_break_result_parsing(self):
        out = run_checks(
            "print('noise')\ndef f(x):\n    return x\n", "f", [{"args": [5], "expected": 5}]
        )
        self.assertEqual(out["status"], "completed")


if __name__ == "__main__":
    unittest.main()
