"""End-to-end: one full roguelike run on the mock frozen model.

Asserts the canonical demo arc — 7/12 (58%) baseline, PROMOTE, PROMOTE,
REJECT (plausible-but-wrong unicode skill), REJECT (spurious style skill),
10/12 (83%) final — plus receipt-chain verification, tamper detection, and
exact clean-slate repro.
"""

import json
import tempfile
import unittest
from pathlib import Path

from learning_layer.agents.base import BASE_PROMPT
from learning_layer.agents.mock import MockCoder
from learning_layer.demo_tasks import EVAL_SUITE_NAME, TRAIN_SUITE_NAME, eval_tasks, train_tasks
from learning_layer.extras import export_sft
from learning_layer.orchestrate import run_loop
from learning_layer.registry import genesis_policy, keygen, verify_store
from learning_layer.report import emit_skills, render_report, streak
from learning_layer.repro import repro_receipt
from learning_layer.store import Store
from learning_layer.suite import freeze_suite

_silent = lambda *a, **k: None  # noqa: E731


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.store = Store(Path(cls._tmp.name) / "store")
        cls.store.init()
        keygen(cls.store)
        freeze_suite(cls.store, EVAL_SUITE_NAME, eval_tasks())
        freeze_suite(cls.store, TRAIN_SUITE_NAME, train_tasks())
        cls.store.set_head(genesis_policy(cls.store, MockCoder.model_id, BASE_PROMPT))
        cls.run_doc = run_loop(cls.store, "mock", cycles=4, k=2, log=_silent)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_canonical_arc(self):
        run = self.run_doc
        self.assertEqual(run["initial"]["band"], [7, 7])   # 58% baseline
        self.assertEqual(run["final"]["band"], [10, 10])   # 83% final
        decisions = [(c["skill_category"], c["decision"]) for c in run["cycles"]]
        self.assertEqual(decisions, [
            ("empty-input", "PROMOTE"),
            ("off-by-one", "PROMOTE"),
            ("unicode-decode", "REJECT"),   # plausible-but-wrong: the gate's job
            ("style-docstring", "REJECT"),  # spurious style skill: the gate's job
        ])
        self.assertEqual((run["promotions"], run["rejections"], run["skips"]), (2, 2, 0))

    def test_receipt_chain_verifies(self):
        report = verify_store(self.store)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["receipts"], 4)

    def test_band_width_zero_for_deterministic_agent(self):
        for env in self.store.receipts():
            for side in ("baseline", "candidate"):
                band = env["payload"][side]["band"]
                self.assertEqual(band[0], band[1])

    def test_tamper_detection(self):
        path = self.store.receipt_path(2)
        original = path.read_text(encoding="utf-8")
        try:
            doc = json.loads(original)
            doc["payload"]["candidate"]["replicates"][0]["passed"] += 1
            path.write_text(json.dumps(doc), encoding="utf-8")
            report = verify_store(self.store)
            self.assertFalse(report["ok"])
            self.assertTrue(any("payload hash mismatch" in e for e in report["errors"]))
        finally:
            path.write_text(original, encoding="utf-8")
        self.assertTrue(verify_store(self.store)["ok"])

    def test_chain_break_detection(self):
        path = self.store.receipt_path(3)
        original = path.read_text(encoding="utf-8")
        try:
            doc = json.loads(original)
            doc["payload"]["prev"] = "sha256:" + "0" * 64
            path.write_text(json.dumps(doc), encoding="utf-8")
            errors = verify_store(self.store)["errors"]
            self.assertTrue(any("chain break" in e for e in errors), errors)
        finally:
            path.write_text(original, encoding="utf-8")

    def test_clean_slate_repro_matches(self):
        for seq in (1, 3):  # one PROMOTE, one REJECT
            result = repro_receipt(self.store, seq)
            self.assertTrue(result["match"], result)

    def test_promoted_lineage_and_emit(self):
        head = self.store.get_head()
        policy = self.store.get("policies", head)
        names = [self.store.get("skills", sid)["name"] for sid in policy["skills"]]
        self.assertEqual(names, ["empty-input-guard", "boundary-off-by-one"])
        block = emit_skills(self.store)
        self.assertIn("empty-input-guard", block)
        self.assertNotIn("unicode-decode-hygiene", block)  # rejected skills never deploy

    def test_report_and_streak(self):
        text = render_report(self.store, self.run_doc)
        self.assertIn("This Week's Run", text)
        self.assertIn("PROMOTE", text)
        self.assertIn("Caveats", text)  # mock runs must carry the disclaimer
        s = streak(self.store)
        self.assertEqual(s["consecutive_no_lift"], 0)  # run had promotions

    def test_sft_export(self):
        out = Path(self._tmp.name) / "dataset.jsonl"
        count = export_sft(self.store, out)
        self.assertGreater(count, 50)
        first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual([m["role"] for m in first["messages"]], ["system", "user", "assistant"])

    def test_episodes_are_hash_valid_evidence(self):
        ids = self.store.list_ids("episodes")
        self.assertGreater(len(ids), 100)  # eval replicates + training captures
        sample = self.store.get("episodes", ids[0])
        self.assertTrue(self.store.verify_doc("episodes", sample))


if __name__ == "__main__":
    unittest.main()
