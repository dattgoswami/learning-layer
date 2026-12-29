import unittest

from learning_layer.distill import classify_failure, distill


def _episode(task_id, cases, status="failed"):
    return {
        "task_id": task_id,
        "episode_id": f"sha256:{task_id}",
        "outcome": {"status": status, "cases": cases},
    }


def _fail(args, expected, got=None, exception=None):
    return {"ok": False, "args": args, "expected": expected, "got": got,
            "exception": exception, "message": None, "case": 0}


EMPTY = _fail("([],)", "None", exception="IndexError")
BOUNDARY = _fail("(0, 0)", "[0]", got="[]")
UNICODE = _fail("('über',)", "4", got="5")
OTHER = _fail("('aa', 'aa')", "2", got="1")


class TestClassification(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(classify_failure(EMPTY), "empty-input")
        self.assertEqual(classify_failure(_fail("('',)", "''", got="None")), "empty-input")
        self.assertEqual(classify_failure(BOUNDARY), "off-by-one")
        self.assertEqual(classify_failure(_fail("([1, 2, 3], 0)", "[]", got="[1, 2, 3]")), "off-by-one")
        self.assertEqual(classify_failure(UNICODE), "unicode")
        self.assertEqual(classify_failure(OTHER), "other")

    def test_rule_priority_empty_before_boundary(self):
        # args contain [] AND expected/got have a prefix shape: empty wins
        case = _fail("([],)", "[1]", got="[]")
        self.assertEqual(classify_failure(case), "empty-input")


class TestDistill(unittest.TestCase):
    def test_highest_support_cluster_wins(self):
        eps = [
            _episode("a", [EMPTY]), _episode("b", [EMPTY]), _episode("c", [EMPTY]),
            _episode("d", [BOUNDARY]), _episode("e", [BOUNDARY]),
        ]
        result = distill(eps)
        self.assertEqual(result["skill"]["category"], "empty-input")
        self.assertEqual(result["skill"]["provenance"]["support"], 3)

    def test_alphabetical_tiebreak_on_equal_support(self):
        eps = [
            _episode("d", [BOUNDARY]), _episode("e", [BOUNDARY]),
            _episode("u1", [UNICODE]), _episode("u2", [UNICODE]),
        ]
        self.assertEqual(distill(eps)["skill"]["category"], "off-by-one")

    def test_excluded_category_is_skipped(self):
        eps = [_episode("u1", [UNICODE]), _episode("u2", [UNICODE]),
               _episode("ok", [], status="completed")]
        result = distill(eps, excluded_categories={"unicode-decode"})
        self.assertEqual(result["skill"]["category"], "style-docstring")

    def test_below_min_support_falls_back_to_style_skill(self):
        eps = [_episode("x", [OTHER]), _episode("ok", [], status="completed")]
        result = distill(eps)
        self.assertEqual(result["skill"]["category"], "style-docstring")
        self.assertEqual(result["skill"]["confidence"], "low")

    def test_no_failures_yields_no_skill(self):
        eps = [_episode("ok", [], status="completed")]
        self.assertIsNone(distill(eps)["skill"])

    def test_everything_exhausted_yields_no_skill(self):
        eps = [_episode("x", [OTHER]), _episode("ok", [], status="completed")]
        result = distill(eps, excluded_categories={"style-docstring"})
        self.assertIsNone(result["skill"])

    def test_error_episode_clusters_as_other(self):
        eps = [_episode("t", [], status="error"), _episode("t2", [], status="error")]
        result = distill(eps)
        clusters = {c["cluster"]: c["support"] for c in result["clusters"]}
        self.assertEqual(clusters.get("other"), 2)


if __name__ == "__main__":
    unittest.main()
