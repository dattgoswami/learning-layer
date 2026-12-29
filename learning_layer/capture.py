"""Episode capture: run an agent over a suite and record raw evidence.

Every attempt — train, eval, calibration replicate — becomes a
content-addressed episode document. Episodes are the raw asset; everything
downstream (skills, receipts, SFT exports) must be derivable from them.
"""

from __future__ import annotations

import time

from learning_layer.checker import run_checks
from learning_layer.jcs import sha256_hex
from learning_layer.store import Store

SCHEMA = "episode/v1"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def attempt_task(
    agent,
    task: dict,
    suite_id: str,
    policy_id: str,
    system_prompt: str,
    skills: list[dict],
    *,
    run_id: str,
    cycle: int,
    label: str,
    replicate: int,
) -> dict:
    started = time.monotonic()
    try:
        proposal = agent.propose(task, system_prompt, skills)
        outcome = run_checks(proposal["code"], task["fn_name"], task["cases"])
        code, raw, usage = proposal["code"], proposal["raw"], proposal["usage"]
    except Exception as exc:  # agent-side failure is evidence too, not a crash
        code, raw, usage = "", "", {}
        outcome = {
            "status": "error",
            "passed": 0,
            "total": len(task["cases"]),
            "error": f"agent-error: {type(exc).__name__}: {exc}"[:300],
            "cases": [],
        }
    wall_ms = int((time.monotonic() - started) * 1000)

    return {
        "schema": SCHEMA,
        "run_id": run_id,
        "cycle": cycle,
        "label": label,
        "replicate": replicate,
        "suite_id": suite_id,
        "task_id": task["task_id"],
        "agent": agent.name,
        "model_id": agent.model_id,
        "policy_id": policy_id,
        "steps": [
            {"type": "system_ref", "sha256": sha256_hex(system_prompt.encode("utf-8"))},
            {"type": "user", "content": task["prompt"]},
            {"type": "assistant", "content": raw},
            {"type": "final", "artifact": {"kind": "python-function", "content": code}},
        ],
        "outcome": outcome,
        "usage": {**usage, "wall_ms": wall_ms},
        "created_at": _now(),
        "tags": [],
    }


def run_suite(
    store: Store | None,
    agent,
    suite: dict,
    policy_id: str,
    system_prompt: str,
    skills: list[dict],
    *,
    run_id: str,
    cycle: int,
    label: str,
    replicate: int = 0,
    save: bool = True,
) -> dict:
    """One pass over a suite. Returns a replicate record with per-task results."""
    tasks_result: dict[str, bool] = {}
    episodes: list[dict] = []
    episode_ids: list[str] = []
    for task in suite["tasks"]:
        episode = attempt_task(
            agent, task, suite["suite_id"], policy_id, system_prompt, skills,
            run_id=run_id, cycle=cycle, label=label, replicate=replicate,
        )
        tasks_result[task["task_id"]] = episode["outcome"]["status"] == "completed"
        if save and store is not None:
            episode["episode_id"] = store.put("episodes", episode)
            episode_ids.append(episode["episode_id"])
        episodes.append(episode)
    return {
        "passed": sum(tasks_result.values()),
        "total": len(tasks_result),
        "tasks": tasks_result,
        "episode_ids": episode_ids,
        "episodes": episodes,
    }


def evaluate_policy(
    store: Store | None,
    agent,
    suite: dict,
    policy_id: str,
    system_prompt: str,
    skills: list[dict],
    *,
    k: int,
    run_id: str,
    cycle: int,
    label: str,
    save: bool = True,
) -> dict:
    """k calibration replicates of the frozen suite under one policy."""
    replicates = []
    for r in range(k):
        rep = run_suite(
            store, agent, suite, policy_id, system_prompt, skills,
            run_id=run_id, cycle=cycle, label=label, replicate=r, save=save,
        )
        replicates.append({k_: rep[k_] for k_ in ("passed", "total", "tasks", "episode_ids")})
    passes = [r["passed"] for r in replicates]
    return {"replicates": replicates, "band_min": min(passes), "band_max": max(passes)}
