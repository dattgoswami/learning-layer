"""The roguelike run: frozen suite, frozen model, N cycles, publish whatever happens.

Each cycle: capture training episodes under the current policy -> distill one
candidate skill -> evaluate candidate on the frozen eval suite (k replicates)
-> gate -> signed receipt -> promote or reject. Wins and honest nulls both
produce the same artifact: a receipt chain and a run report.

Baseline handling: by default a promoted candidate's evaluation becomes the
next cycle's baseline (sound for deterministic agents; cheap). For stochastic
agents pass fresh_baseline=True — reusing a winner's replicates as the next
baseline embeds the winner's-curse bias (docs/DESIGN.md).
"""

from __future__ import annotations

import json
import time

from learning_layer import HARNESS, gate
from learning_layer.agents.base import get_agent, render_system_prompt
from learning_layer.capture import evaluate_policy, run_suite
from learning_layer.distill import distill
from learning_layer.registry import (
    extend_policy,
    genesis_policy,
    load_signer,
    load_skills,
    make_receipt_payload,
    sign_and_append,
)
from learning_layer.report import render_report
from learning_layer.store import Store, StoreError
from learning_layer.suite import load_suite

RUN_SCHEMA = "run/v1"


def _resolve_head_policy(store: Store, agent, new_lineage: bool) -> str:
    head = store.get_head()
    if head and not new_lineage:
        policy = store.get("policies", head)
        if policy["base_model"] != agent.model_id:
            raise StoreError(
                f"policies/HEAD tracks base_model {policy['base_model']!r} but agent is "
                f"{agent.model_id!r} — pass --new-lineage to start a fresh lineage for this model"
            )
        return head
    from learning_layer.agents.base import BASE_PROMPT

    policy_id = genesis_policy(store, agent.model_id, BASE_PROMPT)
    store.set_head(policy_id)
    return policy_id


def run_loop(
    store: Store,
    agent_name: str = "mock",
    *,
    model_id: str | None = None,
    cycles: int = 4,
    k: int = 3,
    eval_suite_ref: str = "demo-eval-v1",
    train_suite_ref: str = "demo-train-v1",
    max_regressions: int = 0,
    fresh_baseline: bool = False,
    new_lineage: bool = False,
    log=print,
) -> dict:
    store.require()
    signer = load_signer(store)
    agent = get_agent(agent_name, model_id)
    eval_suite = load_suite(store, eval_suite_ref)
    train_suite = load_suite(store, train_suite_ref)

    run_id = "run-" + time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    policy_id = _resolve_head_policy(store, agent, new_lineage)
    policy = store.get("policies", policy_id)
    skills = load_skills(store, policy)
    system_prompt = render_system_prompt(policy["base_prompt"], skills)

    log(f"[{run_id}] agent={agent.name} model={agent.model_id} k={k} "
        f"eval={eval_suite['name']} ({eval_suite['task_count']} tasks) train={train_suite['name']}")

    baseline = evaluate_policy(
        store, agent, eval_suite, policy_id, system_prompt, skills,
        k=k, run_id=run_id, cycle=0, label="eval-baseline",
    )
    total = baseline["replicates"][0]["total"]
    initial_band = [baseline["band_min"], baseline["band_max"]]
    log(f"[{run_id}] baseline band [{baseline['band_min']},{baseline['band_max']}]/{total} "
        f"({'width 0 — deterministic' if baseline['band_min'] == baseline['band_max'] else 'stochastic'})")

    # A hypothesis the gate already receipted as REJECT stays rejected for this
    # lineage — the distiller must find something new rather than thrash.
    rejected_categories: set[str] = {
        env["payload"]["candidate"]["skill_category"]
        for env in store.receipts()
        if env["payload"]["decision"] == "REJECT"
    }
    if rejected_categories:
        log(f"[{run_id}] carrying receipted rejections: {', '.join(sorted(rejected_categories))}")
    cycles_out: list[dict] = []

    for cycle in range(1, cycles + 1):
        train = run_suite(
            store, agent, train_suite, policy_id, system_prompt, skills,
            run_id=run_id, cycle=cycle, label="train",
        )
        proposal = distill(train["episodes"], frozenset(rejected_categories))
        if proposal["skill"] is None:
            log(f"[{run_id}] cycle {cycle}: SKIP — {proposal['note']}")
            cycles_out.append({"cycle": cycle, "skipped": True, "note": proposal["note"]})
            continue

        skill_id = store.put("skills", proposal["skill"])
        skill = store.get("skills", skill_id)
        candidate_policy_id = extend_policy(
            store, policy, skill_id, note=f"candidate: cycle {cycle} of {run_id}"
        )
        candidate_policy = store.get("policies", candidate_policy_id)
        candidate_skills = [*skills, skill]
        candidate_prompt = render_system_prompt(candidate_policy["base_prompt"], candidate_skills)

        if fresh_baseline and cycle > 1:
            baseline = evaluate_policy(
                store, agent, eval_suite, policy_id, system_prompt, skills,
                k=k, run_id=run_id, cycle=cycle, label="eval-baseline",
            )

        candidate_eval = evaluate_policy(
            store, agent, eval_suite, candidate_policy_id, candidate_prompt, candidate_skills,
            k=k, run_id=run_id, cycle=cycle, label="eval-candidate",
        )
        verdict = gate.decide(baseline, candidate_eval, max_regressions)
        payload = make_receipt_payload(
            store,
            run_id=run_id, cycle=cycle, agent_name=agent.name, model_id=agent.model_id,
            eval_suite_id=eval_suite["suite_id"], train_suite_id=train_suite["suite_id"], k=k,
            baseline_policy_id=policy_id, candidate_policy_id=candidate_policy_id,
            skill=skill, baseline_eval=baseline, candidate_eval=candidate_eval,
            verdict=verdict, baseline_carried=(cycle > 1 and not fresh_baseline),
        )
        envelope = sign_and_append(store, signer, payload)

        log(f"[{run_id}] cycle {cycle}: {skill['name']} [{skill['category']}] "
            f"baseline [{payload['baseline']['band'][0]},{payload['baseline']['band'][1]}] -> "
            f"candidate [{payload['candidate']['band'][0]},{payload['candidate']['band'][1]}] "
            f"=> {verdict['decision']} (receipt {payload['seq']:06d})")

        cycles_out.append({
            "cycle": cycle,
            "skipped": False,
            "skill_id": skill_id,
            "skill_name": skill["name"],
            "skill_category": skill["category"],
            "baseline_band": payload["baseline"]["band"],
            "candidate_band": payload["candidate"]["band"],
            "decision": verdict["decision"],
            "reason": verdict["reason"],
            "stats": verdict["stats"],
            "receipt_seq": payload["seq"],
            "receipt_hash": envelope["payload_hash"],
        })

        if verdict["decision"] == "PROMOTE":
            policy_id, policy = candidate_policy_id, candidate_policy
            skills, system_prompt = candidate_skills, candidate_prompt
            store.set_head(policy_id)
            baseline = candidate_eval
        else:
            rejected_categories.add(skill["category"])

    decisions = [c.get("decision") for c in cycles_out if not c.get("skipped")]
    run_doc = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "harness": HARNESS,
        "agent": agent.name,
        "model_id": agent.model_id,
        "k": k,
        "cycles_requested": cycles,
        "eval_suite_id": eval_suite["suite_id"],
        "train_suite_id": train_suite["suite_id"],
        "initial": {"band": initial_band, "total": total},
        "final": {"band": [baseline["band_min"], baseline["band_max"]], "total": total},
        "head_policy": policy_id,
        "promotions": decisions.count("PROMOTE"),
        "rejections": decisions.count("REJECT"),
        "skips": sum(1 for c in cycles_out if c.get("skipped")),
        "cycles": cycles_out,
    }

    run_dir = store.run_dir(run_id)
    (run_dir / "run.json").write_text(
        json.dumps(run_doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "report.md").write_text(render_report(store, run_doc), encoding="utf-8")

    log(f"[{run_id}] done: {run_doc['promotions']} PROMOTE / {run_doc['rejections']} REJECT / "
        f"{run_doc['skips']} SKIP — {initial_band[1]}/{total} -> {baseline['band_min']}/{total}")
    log(f"[{run_id}] report: {run_dir / 'report.md'}")
    return run_doc
