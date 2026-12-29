"""Clean-slate repro: re-execute a receipt's gate evaluation from the store.

Loads the receipt, verifies its hash and signature, reconstructs both
policies from content-addressed documents, re-runs the k replicates fresh
(nothing is written), and compares per-task results against what the receipt
recorded. For a deterministic agent the match must be exact; for a stochastic
agent the comparison is reported but not asserted.
"""

from __future__ import annotations

from learning_layer.agents.base import get_agent, render_system_prompt
from learning_layer.capture import evaluate_policy
from learning_layer.jcs import canonicalize, sha256_hex
from learning_layer.registry import load_skills
from learning_layer.signing import verify_signature
from learning_layer.store import Store, StoreError


def repro_receipt(store: Store, seq: int) -> dict:
    receipts = store.receipts()
    if not 1 <= seq <= len(receipts):
        raise StoreError(f"no receipt {seq} (store has {len(receipts)})")
    envelope = receipts[seq - 1]
    payload = envelope["payload"]

    body = canonicalize(payload)
    if "sha256:" + sha256_hex(body) != envelope["payload_hash"]:
        raise StoreError(f"receipt {seq}: payload hash mismatch — refusing to repro a tampered receipt")
    if not verify_signature(envelope["public_key"], body, envelope["signature"]):
        raise StoreError(f"receipt {seq}: signature invalid — refusing to repro a tampered receipt")

    agent = get_agent(payload["agent"], payload["model_id"] if payload["agent"] == "claude" else None)
    suite = store.get("suites", payload["eval_suite_id"])

    sides = {}
    all_match = True
    for side in ("baseline", "candidate"):
        recorded = payload[side]
        policy = store.get("policies", recorded["policy_id"])
        skills = load_skills(store, policy)
        prompt = render_system_prompt(policy["base_prompt"], skills)
        fresh = evaluate_policy(
            None, agent, suite, recorded["policy_id"], prompt, skills,
            k=payload["k"], run_id=f"repro-{seq:06d}", cycle=payload["cycle"],
            label="repro", save=False,
        )
        fresh_band = [fresh["band_min"], fresh["band_max"]]
        mismatched: list[str] = []
        for i, rep in enumerate(fresh["replicates"]):
            recorded_tasks = recorded["replicates"][min(i, len(recorded["replicates"]) - 1)]["tasks"]
            mismatched += [
                f"rep{i}:{task}" for task, ok in rep["tasks"].items() if recorded_tasks.get(task) != ok
            ]
        side_match = fresh_band == recorded["band"] and not mismatched
        all_match &= side_match
        sides[side] = {
            "recorded_band": recorded["band"],
            "fresh_band": fresh_band,
            "mismatched_tasks": mismatched,
            "match": side_match,
        }

    return {
        "seq": seq,
        "decision": payload["decision"],
        "deterministic_agent": agent.deterministic,
        "match": all_match,
        "verdict": (
            "MATCH — clean-slate re-execution reproduced the receipt exactly"
            if all_match
            else (
                "DIFFERS — expected for a stochastic agent; compare bands"
                if not agent.deterministic
                else "MISMATCH — deterministic agent failed to reproduce the receipt; investigate"
            )
        ),
        "sides": sides,
    }
