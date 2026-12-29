"""Policies and the signed receipt chain.

A policy is what gets promoted: base model + base prompt + ordered promoted
skills. Policies are content-addressed, so lineage is checkable byte-for-byte.

A receipt is the signed record of one gate decision. Receipts are:
  - canonical  (RFC 8785 JCS bytes are what gets hashed and signed)
  - chained    (each receipt commits to the previous receipt's payload hash)
  - complete   (both PROMOTE and REJECT are receipted — honest nulls score)

verify_store() re-derives everything from bytes on disk: document content
addresses, receipt payload hashes, Ed25519 signatures, and chain links.
"""

from __future__ import annotations

import os
import time

from learning_layer import HARNESS
from learning_layer.jcs import canonicalize, content_hash, sha256_hex
from learning_layer.signing import Signer, backend, verify_signature
from learning_layer.store import ID_FIELDS, Store, StoreError

POLICY_SCHEMA = "policy/v1"
RECEIPT_SCHEMA = "receipt/v1"
ENVELOPE_SCHEMA = "receipt-envelope/v1"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --- policies -----------------------------------------------------------------


def genesis_policy(store: Store, base_model: str, base_prompt: str) -> str:
    doc = {
        "schema": POLICY_SCHEMA,
        "base_model": base_model,
        "base_prompt": base_prompt,
        "skills": [],
        "parent": None,
        "note": "genesis",
    }
    return store.put("policies", doc)


def extend_policy(store: Store, parent: dict, skill_id: str, note: str) -> str:
    doc = {
        "schema": POLICY_SCHEMA,
        "base_model": parent["base_model"],
        "base_prompt": parent["base_prompt"],
        "skills": [*parent["skills"], skill_id],
        "parent": parent["policy_id"],
        "note": note,
    }
    return store.put("policies", doc)


def load_skills(store: Store, policy: dict) -> list[dict]:
    return [store.get("skills", sid) for sid in policy["skills"]]


def policy_lineage(store: Store, policy_id: str) -> list[dict]:
    chain = []
    cursor: str | None = policy_id
    while cursor:
        doc = store.get("policies", cursor)
        chain.append(doc)
        cursor = doc.get("parent")
    return list(reversed(chain))


# --- keys ---------------------------------------------------------------------


def keygen(store: Store, force: bool = False) -> Signer:
    if store.key_path.exists() and not force:
        raise StoreError(f"signing key already exists at {store.key_path} (use --force to replace)")
    signer = Signer.generate()
    store.key_path.write_text(signer.seed_hex + "\n", encoding="utf-8")
    os.chmod(store.key_path, 0o600)
    store.pub_path.write_text(signer.public_key + "\n", encoding="utf-8")
    return signer


def load_signer(store: Store) -> Signer:
    if not store.key_path.exists():
        raise StoreError(f"no signing key at {store.key_path} — run `layer init` or `layer keygen`")
    return Signer.from_seed_hex(store.key_path.read_text(encoding="utf-8"))


# --- receipts -------------------------------------------------------------------


def make_receipt_payload(
    store: Store,
    *,
    run_id: str,
    cycle: int,
    agent_name: str,
    model_id: str,
    eval_suite_id: str,
    train_suite_id: str,
    k: int,
    baseline_policy_id: str,
    candidate_policy_id: str,
    skill: dict,
    baseline_eval: dict,
    candidate_eval: dict,
    verdict: dict,
    baseline_carried: bool,
) -> dict:
    prev = store.receipts()
    return {
        "schema": RECEIPT_SCHEMA,
        "harness": HARNESS,
        "seq": len(prev) + 1,
        "prev": prev[-1]["payload_hash"] if prev else None,
        "created_at": _now(),
        "run_id": run_id,
        "cycle": cycle,
        "agent": agent_name,
        "model_id": model_id,
        "eval_suite_id": eval_suite_id,
        "train_suite_id": train_suite_id,
        "k": k,
        "rule": {"name": verdict["stats"]["rule"], "max_regressions": verdict["stats"]["max_regressions"]},
        "baseline": {
            "policy_id": baseline_policy_id,
            "carried_from_prior_cycle": baseline_carried,
            "band": [baseline_eval["band_min"], baseline_eval["band_max"]],
            "replicates": [
                {"passed": r["passed"], "total": r["total"], "tasks": r["tasks"]}
                for r in baseline_eval["replicates"]
            ],
        },
        "candidate": {
            "policy_id": candidate_policy_id,
            "skill_id": skill["skill_id"],
            "skill_name": skill["name"],
            "skill_category": skill["category"],
            "band": [candidate_eval["band_min"], candidate_eval["band_max"]],
            "replicates": [
                {"passed": r["passed"], "total": r["total"], "tasks": r["tasks"]}
                for r in candidate_eval["replicates"]
            ],
        },
        "stats": {k_: v for k_, v in verdict["stats"].items() if k_ not in ("rule", "max_regressions")},
        "decision": verdict["decision"],
        "reason": verdict["reason"],
    }


def sign_and_append(store: Store, signer: Signer, payload: dict) -> dict:
    body = canonicalize(payload)
    envelope = {
        "schema": ENVELOPE_SCHEMA,
        "payload": payload,
        "payload_hash": "sha256:" + sha256_hex(body),
        "public_key": signer.public_key,
        "key_fingerprint": signer.fingerprint,
        "signing_backend": backend(),
        "signature": signer.sign(body),
    }
    store.append_receipt(envelope)
    return envelope


# --- verification -----------------------------------------------------------------


def verify_store(store: Store) -> dict:
    errors: list[str] = []
    checks: list[str] = []

    # 1. Every content-addressed document re-hashes to its own id.
    doc_count = 0
    for kind in ID_FIELDS:
        for doc_id in store.list_ids(kind):
            doc = store.get(kind, doc_id)
            doc_count += 1
            if not store.verify_doc(kind, doc):
                errors.append(f"{kind}/{doc_id}: content hash mismatch")
    checks.append(f"content addresses: {doc_count} documents re-hashed")

    # 2. Receipt chain: hashes, signatures, links, sequence.
    receipts = store.receipts()
    prev_hash = None
    for i, env in enumerate(receipts, start=1):
        payload = env["payload"]
        label = f"receipt {i:06d}"
        if payload.get("seq") != i:
            errors.append(f"{label}: sequence gap (payload seq {payload.get('seq')})")
        body = canonicalize(payload)
        if "sha256:" + sha256_hex(body) != env["payload_hash"]:
            errors.append(f"{label}: payload hash mismatch (contents were altered)")
        elif not verify_signature(env["public_key"], body, env["signature"]):
            errors.append(f"{label}: signature verification FAILED")
        if payload.get("prev") != prev_hash:
            errors.append(f"{label}: chain break (prev does not match prior receipt)")
        prev_hash = env["payload_hash"]

        for kind, ref in (
            ("suites", payload["eval_suite_id"]),
            ("suites", payload["train_suite_id"]),
            ("policies", payload["baseline"]["policy_id"]),
            ("policies", payload["candidate"]["policy_id"]),
            ("skills", payload["candidate"]["skill_id"]),
        ):
            if not store.has(kind, ref):
                errors.append(f"{label}: referenced {kind[:-1]} {ref[:20]}... missing from store")
    checks.append(f"receipt chain: {len(receipts)} receipts, signatures + links verified")

    # 3. HEAD points at a real policy.
    head = store.get_head()
    if head and not store.has("policies", head):
        errors.append(f"policies/HEAD points at missing policy {head}")
    checks.append(f"HEAD: {head[:23] + '...' if head else '(unset)'}")

    return {"ok": not errors, "checks": checks, "errors": errors, "receipts": len(receipts)}
