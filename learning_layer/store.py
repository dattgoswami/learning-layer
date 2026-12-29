"""Content-addressed document store.

Layout under the store root (default ``./layer-store``):

    episodes/<hex>.json    raw evidence, one file per episode
    skills/<hex>.json      distilled candidate/promoted skills
    policies/<hex>.json    policy versions (base prompt + ordered skill ids)
    policies/HEAD          id of the currently promoted policy
    suites/<hex>.json      frozen task suites
    receipts/000001.json   signed gate decisions, hash-chained in sequence
    runs/<run-id>/         run.json + report.md per roguelike run
    keys/signing.key       Ed25519 seed (hex, 0600); signing.pub alongside
    sft/                   exported fine-tuning datasets

Every document in episodes/skills/policies/suites carries its own content
address (``sha256:<hex>`` over the RFC 8785 form minus the id field), so a
verifier can recompute every id from bytes on disk. Receipts are ordered and
chained instead of content-addressed by name; their integrity comes from the
payload hash + signature + prev link.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from learning_layer.jcs import content_hash

ID_FIELDS = {
    "episodes": "episode_id",
    "skills": "skill_id",
    "policies": "policy_id",
    "suites": "suite_id",
}

_DIRS = ("episodes", "skills", "policies", "suites", "receipts", "runs", "keys", "sft")


class StoreError(Exception):
    pass


class Store:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)

    # --- lifecycle -----------------------------------------------------------

    def init(self) -> None:
        for name in _DIRS:
            (self.root / name).mkdir(parents=True, exist_ok=True)

    def exists(self) -> bool:
        return (self.root / "receipts").is_dir()

    def require(self) -> "Store":
        if not self.exists():
            raise StoreError(f"no store at {self.root} — run `layer init` first")
        return self

    # --- content-addressed documents ----------------------------------------

    def put(self, kind: str, doc: dict) -> str:
        id_field = ID_FIELDS[kind]
        body = {k: v for k, v in doc.items() if k != id_field}
        doc_id = content_hash(body)
        body[id_field] = doc_id
        path = self._doc_path(kind, doc_id)
        if not path.exists():
            path.write_text(
                json.dumps(body, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return doc_id

    def get(self, kind: str, ref: str) -> dict:
        return json.loads(self._doc_path(kind, self.resolve(kind, ref)).read_text(encoding="utf-8"))

    def has(self, kind: str, doc_id: str) -> bool:
        return self._doc_path(kind, doc_id).exists()

    def list_ids(self, kind: str) -> list[str]:
        d = self.root / kind
        if not d.is_dir():
            return []
        return sorted("sha256:" + p.stem for p in d.glob("*.json"))

    def resolve(self, kind: str, ref: str) -> str:
        """Resolve a full id, bare hex, or unambiguous hex prefix (>= 6 chars)."""
        hexpart = ref.split(":", 1)[1] if ref.startswith("sha256:") else ref
        if self._doc_path(kind, "sha256:" + hexpart).exists():
            return "sha256:" + hexpart
        if len(hexpart) < 6:
            raise StoreError(f"ref too short to resolve in {kind}: {ref!r}")
        matches = [i for i in self.list_ids(kind) if i.startswith("sha256:" + hexpart)]
        if len(matches) == 1:
            return matches[0]
        raise StoreError(
            f"{'ambiguous' if matches else 'unknown'} {kind} ref {ref!r}"
            + (f" ({len(matches)} matches)" if matches else "")
        )

    def verify_doc(self, kind: str, doc: dict) -> bool:
        id_field = ID_FIELDS[kind]
        claimed = doc.get(id_field)
        return claimed == content_hash(doc, exclude=(id_field,))

    def _doc_path(self, kind: str, doc_id: str) -> Path:
        if kind not in ID_FIELDS:
            raise StoreError(f"unknown document kind {kind!r}")
        return self.root / kind / (doc_id.removeprefix("sha256:") + ".json")

    # --- receipts (ordered, chained) ------------------------------------------

    def receipt_count(self) -> int:
        return len(list((self.root / "receipts").glob("*.json")))

    def append_receipt(self, envelope: dict) -> Path:
        seq = envelope["payload"]["seq"]
        path = self.root / "receipts" / f"{seq:06d}.json"
        if path.exists():
            raise StoreError(f"receipt seq {seq} already exists")
        path.write_text(
            json.dumps(envelope, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path

    def receipts(self) -> list[dict]:
        files = sorted((self.root / "receipts").glob("*.json"))
        return [json.loads(f.read_text(encoding="utf-8")) for f in files]

    def receipt_path(self, seq: int) -> Path:
        return self.root / "receipts" / f"{seq:06d}.json"

    # --- policy HEAD -----------------------------------------------------------

    def get_head(self) -> str | None:
        path = self.root / "policies" / "HEAD"
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8").strip() or None

    def set_head(self, policy_id: str) -> None:
        (self.root / "policies" / "HEAD").write_text(policy_id + "\n", encoding="utf-8")

    # --- runs -------------------------------------------------------------------

    def run_dir(self, run_id: str) -> Path:
        d = self.root / "runs" / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def run_ids(self) -> list[str]:
        d = self.root / "runs"
        if not d.is_dir():
            return []
        return sorted(p.name for p in d.iterdir() if (p / "run.json").exists())

    def get_run(self, run_id: str) -> dict:
        return json.loads((self.root / "runs" / run_id / "run.json").read_text(encoding="utf-8"))

    # --- keys ---------------------------------------------------------------------

    @property
    def key_path(self) -> Path:
        return self.root / "keys" / "signing.key"

    @property
    def pub_path(self) -> Path:
        return self.root / "keys" / "signing.pub"
