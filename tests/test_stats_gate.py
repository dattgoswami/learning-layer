import unittest

from learning_layer import gate, stats


def _eval(*reps):
    """reps: list of dict task->bool"""
    return {
        "replicates": [
            {"passed": sum(r.values()), "total": len(r), "tasks": r} for r in reps
        ],
        "band_min": min(sum(r.values()) for r in reps),
        "band_max": max(sum(r.values()) for r in reps),
    }


A_PASS = {"t1": True, "t2": True, "t3": False}
B_BETTER = {"t1": True, "t2": True, "t3": True}
C_REGRESS = {"t1": False, "t2": True, "t3": True}


class TestStats(unittest.TestCase):
    def test_band(self):
        ev = _eval(A_PASS, B_BETTER)
        self.assertEqual(stats.band(ev), (2, 3))

    def test_flip_table(self):
        fixed, regressed = stats.flip_table(_eval(A_PASS, A_PASS), _eval(B_BETTER, B_BETTER))
        self.assertEqual(fixed, ["t3"])
        self.assertEqual(regressed, [])
        fixed, regressed = stats.flip_table(_eval(A_PASS, A_PASS), _eval(C_REGRESS, C_REGRESS))
        self.assertEqual(fixed, ["t3"])
        self.assertEqual(regressed, ["t1"])

    def test_flip_table_is_conservative_across_replicates(self):
        # candidate passes t3 in only one replicate -> not "fixed"
        fixed, _ = stats.flip_table(_eval(A_PASS, A_PASS), _eval(B_BETTER, A_PASS))
        self.assertEqual(fixed, [])
        # candidate fails t1 in only one replicate -> still a regression
        _, regressed = stats.flip_table(_eval(A_PASS, A_PASS), _eval(C_REGRESS, A_PASS))
        self.assertEqual(regressed, ["t1"])

    def test_mcnemar_exact_values(self):
        self.assertEqual(stats.mcnemar_exact_p_ppm(0, 0), 1_000_000)
        self.assertEqual(stats.mcnemar_exact_p_ppm(1, 0), 1_000_000)  # 2 * P(X<=0) = 2/2
        self.assertEqual(stats.mcnemar_exact_p_ppm(2, 0), 500_000)    # 2 * 1/4
        self.assertEqual(stats.mcnemar_exact_p_ppm(3, 1), 625_000)    # 2 * 5/16
        self.assertEqual(stats.mcnemar_exact_p_ppm(6, 0), 31_250)     # 2 * 1/64

    def test_rate_bp(self):
        self.assertEqual(stats.rate_bp(7, 12), 5833)
        self.assertEqual(stats.rate_bp(0, 0), 0)


class TestGate(unittest.TestCase):
    def test_promote_when_band_cleared(self):
        verdict = gate.decide(_eval(A_PASS, A_PASS), _eval(B_BETTER, B_BETTER))
        self.assertEqual(verdict["decision"], "PROMOTE")
        self.assertEqual(verdict["stats"]["lift"], 1)

    def test_reject_when_inside_band(self):
        verdict = gate.decide(_eval(A_PASS, A_PASS), _eval(A_PASS, A_PASS))
        self.assertEqual(verdict["decision"], "REJECT")
        self.assertIn("does not clear", verdict["reason"])

    def test_regression_veto_even_with_equal_count(self):
        verdict = gate.decide(_eval(A_PASS, A_PASS), _eval(C_REGRESS, C_REGRESS))
        self.assertEqual(verdict["decision"], "REJECT")
        self.assertIn("regression", verdict["reason"])

    def test_noise_cannot_promote(self):
        # candidate's best replicate is higher, but its worst is not above
        # the baseline's best -> stays inside the band -> REJECT
        verdict = gate.decide(_eval(A_PASS, A_PASS), _eval(B_BETTER, A_PASS))
        self.assertEqual(verdict["decision"], "REJECT")

    def test_max_regressions_escape_hatch(self):
        verdict = gate.decide(
            _eval(A_PASS, A_PASS),
            _eval({"t1": False, "t2": True, "t3": True, "t4": True},
                  {"t1": False, "t2": True, "t3": True, "t4": True}),
            max_regressions=1,
        )
        self.assertEqual(verdict["decision"], "PROMOTE")


if __name__ == "__main__":
    unittest.main()
