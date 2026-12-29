"""The eval gate: variance-band-strict promotion rule.

PROMOTE if and only if:
  1. the candidate's WORST replicate beats the baseline's BEST replicate
     (strictly outside the variance band — noise can never promote), and
  2. no task regresses beyond max_regressions (default 0: a task that
     passed every baseline replicate must not fail any candidate replicate).

REJECT is a first-class outcome, not a failure of the system — it is the
system. Both outcomes produce a signed receipt.
"""

from __future__ import annotations

from learning_layer import stats

RULE = "variance-band-strict"


def decide(baseline: dict, candidate: dict, max_regressions: int = 0) -> dict:
    base_min, base_max = stats.band(baseline)
    cand_min, cand_max = stats.band(candidate)
    fixed, regressed = stats.flip_table(baseline, candidate)
    lift = cand_min - base_max
    total = baseline["replicates"][0]["total"]

    reasons = []
    if len(regressed) > max_regressions:
        reasons.append(
            f"{len(regressed)} regression(s) exceed max {max_regressions}: {', '.join(regressed)}"
        )
    if lift <= 0:
        reasons.append(
            f"candidate band min {cand_min}/{total} does not clear baseline band max {base_max}/{total}"
        )

    if reasons:
        decision, reason = "REJECT", "; ".join(reasons)
    else:
        decision = "PROMOTE"
        reason = (
            f"candidate band [{cand_min},{cand_max}] clears baseline band "
            f"[{base_min},{base_max}] by {lift} task(s); regressions {len(regressed)} <= {max_regressions}"
        )

    return {
        "decision": decision,
        "reason": reason,
        "stats": {
            "rule": RULE,
            "max_regressions": max_regressions,
            "lift": lift,
            "fixed": fixed,
            "regressed": regressed,
            "baseline_rate_bp": stats.rate_bp(base_max, total),
            "candidate_rate_bp": stats.rate_bp(cand_min, total),
            "mcnemar_p_ppm": stats.mcnemar_exact_p_ppm(len(fixed), len(regressed)),
        },
    }
