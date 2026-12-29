"""Run reports ("This Week's Run"), the kill-condition tracker, and skill emit."""

from __future__ import annotations

import json

from learning_layer.registry import policy_lineage
from learning_layer.store import Store

KILL_THRESHOLD = 3


def _pct(passed: int, total: int) -> str:
    return f"{passed * 100 / total:.0f}%" if total else "n/a"


def _short(ref: str) -> str:
    return ref.removeprefix("sha256:")[:12]


def streak(store: Store) -> dict:
    """Consecutive most-recent runs with zero promotions, vs the kill condition."""
    runs = [store.get_run(rid) for rid in store.run_ids()]
    consecutive = 0
    for run in reversed(runs):
        if run.get("promotions", 0) == 0:
            consecutive += 1
        else:
            break
    return {
        "runs_total": len(runs),
        "consecutive_no_lift": consecutive,
        "threshold": KILL_THRESHOLD,
        "kill_condition_met": consecutive >= KILL_THRESHOLD,
    }


def render_report(store: Store, run: dict) -> str:
    total = run["initial"]["total"]
    i_lo, i_hi = run["initial"]["band"]
    f_lo, f_hi = run["final"]["band"]
    receipts = store.receipts()
    fingerprint = receipts[-1]["key_fingerprint"] if receipts else "(no receipts)"
    band_note = (
        "variance band width 0 across replicates (deterministic agent)"
        if i_lo == i_hi and f_lo == f_hi
        else "stochastic agent: bands reflect real replicate variance"
    )

    lines: list[str] = []
    add = lines.append
    add(f"# This Week's Run — {run['run_id']}")
    add("")
    add(f"- **Date:** {run['created_at']}")
    add(f"- **Harness:** {run['harness']}")
    add(f"- **Agent / frozen model:** {run['agent']} / `{run['model_id']}`")
    add(f"- **Frozen eval suite:** `{_short(run['eval_suite_id'])}` ({total} tasks) — training pool `{_short(run['train_suite_id'])}`")
    add(f"- **Calibration replicates:** k={run['k']} — {band_note}")
    add(f"- **Signing key:** `{fingerprint}`")
    add("")
    add(f"## Result: {i_hi}/{total} ({_pct(i_hi, total)}) -> {f_lo}/{total} ({_pct(f_lo, total)})")
    add("")
    add(f"{run['promotions']} PROMOTE / {run['rejections']} REJECT / {run['skips']} SKIP "
        f"over {run['cycles_requested']} cycles. Every decision below is a signed, chained receipt; "
        "`layer verify` re-derives all of it from bytes on disk.")
    add("")
    add("| cycle | candidate skill | baseline band | candidate band | decision | receipt |")
    add("|---|---|---|---|---|---|")
    for c in run["cycles"]:
        if c.get("skipped"):
            add(f"| {c['cycle']} | — | — | — | SKIP | — |")
            continue
        b, k_ = c["baseline_band"], c["candidate_band"]
        add(
            f"| {c['cycle']} | `{c['skill_name']}` ({c['skill_category']}) "
            f"| [{b[0]},{b[1]}]/{total} | [{k_[0]},{k_[1]}]/{total} "
            f"| **{c['decision']}** | `{c['receipt_seq']:06d}` `{_short(c['receipt_hash'])}` |"
        )
    add("")

    add("## Cycle narratives")
    add("")
    for c in run["cycles"]:
        if c.get("skipped"):
            add(f"**Cycle {c['cycle']} — SKIP.** {c['note']}")
            add("")
            continue
        s = c["stats"]
        add(f"**Cycle {c['cycle']} — {c['decision']}: `{c['skill_name']}`.** {c['reason']}.")
        if s["fixed"]:
            add(f"Fixed: {', '.join(f'`{t}`' for t in s['fixed'])}.")
        if s["regressed"]:
            add(f"Regressed: {', '.join(f'`{t}`' for t in s['regressed'])}.")
        add(f"Exact McNemar p = {s['mcnemar_p_ppm'] / 1_000_000:.3f} "
            f"({len(s['fixed'])} fixed / {len(s['regressed'])} broken — reported for transparency; "
            "the gate is the band rule, and a suite this small is not powered for significance).")
        add("")

    add("## Promoted lineage")
    add("")
    for policy in policy_lineage(store, run["head_policy"]):
        skills = policy["skills"]
        label = policy["note"] if policy["parent"] is None else f"+ skill #{len(skills)}"
        add(f"- `{_short(policy['policy_id'])}` — {label} ({len(skills)} skill(s))")
    add("")

    add("## Reproduce")
    add("")
    add("```bash")
    add("layer verify                     # re-hash every document, verify signatures + chain")
    for c in run["cycles"]:
        if not c.get("skipped"):
            add(f"layer repro --receipt {c['receipt_seq']}        # clean-slate re-execution of cycle {c['cycle']}'s gate")
    add("```")
    add("")

    s = streak(store)
    add("## Kill-condition tracker")
    add("")
    add(f"Consecutive no-lift runs: **{s['consecutive_no_lift']} / {s['threshold']}** "
        f"(runs recorded: {s['runs_total']}).")
    add("If three consecutive runs across different harnesses show no lift outside the variance "
        "band, the thesis is wrong in its current form — publish that, and pivot the asset into "
        "evidence infrastructure.")
    add("")

    if run["agent"] == "mock-coder":
        add("## Caveats — read this before citing numbers")
        add("")
        add("This run used the **deterministic mock frozen-model simulator**. It validates the "
            "harness — capture, distillation, the variance-band gate, signed receipts, clean-slate "
            "repro — with real code execution but a simulated model. **It is not evidence that a "
            "real model improves.** For that claim, run `layer run --agent claude` (or another "
            "real harness) on a frozen suite and publish the receipts, whatever they say.")
        add("")

    return "\n".join(lines)


def emit_skills(store: Store, fmt: str = "markdown") -> str:
    """Render HEAD's promoted skills as a deployable prompt block."""
    head = store.get_head()
    if not head:
        return "(no promoted policy — HEAD is unset)\n"
    policy = store.get("policies", head)
    skills = [store.get("skills", sid) for sid in policy["skills"]]
    if fmt == "json":
        return json.dumps(
            {"policy_id": head, "base_model": policy["base_model"], "skills": skills},
            indent=2, ensure_ascii=False, sort_keys=True,
        ) + "\n"
    lines = [
        "<!-- learning-layer promoted skills -->",
        f"<!-- policy {head} (base model {policy['base_model']}) -->",
        "## Learned skills (eval-gated)",
        "",
    ]
    if not skills:
        lines.append("(none promoted yet)")
    for skill in skills:
        lines += [f"### {skill['name']}", "", skill["text"], ""]
    return "\n".join(lines) + "\n"
