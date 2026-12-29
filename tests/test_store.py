import tempfile
import unittest
from pathlib import Path

from learning_layer.store import Store, StoreError


class TestStore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self._tmp.name) / "store")
        self.store.init()

    def tearDown(self):
        self._tmp.cleanup()

    def test_put_is_content_addressed_and_idempotent(self):
        a = self.store.put("skills", {"schema": "skill/v1", "name": "x", "category": "c", "text": "t"})
        b = self.store.put("skills", {"schema": "skill/v1", "name": "x", "category": "c", "text": "t"})
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("sha256:"))
        self.assertEqual(len(self.store.list_ids("skills")), 1)

    def test_get_by_prefix(self):
        doc_id = self.store.put("skills", {"schema": "skill/v1", "name": "x"})
        self.assertEqual(self.store.get("skills", doc_id[7:19])["skill_id"], doc_id)
        with self.assertRaises(StoreError):
            self.store.resolve("skills", "ffff")  # too short

    def test_verify_doc_detects_mutation(self):
        doc_id = self.store.put("skills", {"schema": "skill/v1", "name": "x"})
        doc = self.store.get("skills", doc_id)
        self.assertTrue(self.store.verify_doc("skills", doc))
        doc["name"] = "tampered"
        self.assertFalse(self.store.verify_doc("skills", doc))

    def test_receipt_sequencing(self):
        self.store.append_receipt({"payload": {"seq": 1}})
        self.store.append_receipt({"payload": {"seq": 2}})
        with self.assertRaises(StoreError):
            self.store.append_receipt({"payload": {"seq": 2}})
        self.assertEqual([r["payload"]["seq"] for r in self.store.receipts()], [1, 2])

    def test_head_roundtrip(self):
        self.assertIsNone(self.store.get_head())
        self.store.set_head("sha256:abc")
        self.assertEqual(self.store.get_head(), "sha256:abc")

    def test_require_on_missing_store(self):
        with self.assertRaises(StoreError):
            Store(Path(self._tmp.name) / "nope").require()


if __name__ == "__main__":
    unittest.main()
