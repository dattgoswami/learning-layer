"""Statistics for the gate: variance band, flip table, exact McNemar.

Every number a receipt stores is an integer (counts, basis points,
parts-per-million) so canonical hashing never touches float formatting.
"""

from __future__ import annotations

from math import comb


def band(evaluation: dict) -> tuple[int, int]:
    passes = [r["passed"] for r in evaluation["replicates"]]
    return min(passes), max(passes)


def consensus(evaluation: dict, mode: str) -> dict[str, bool]:
    """Per-task verdict across replicates: 'all' -> passed every replicate,
    'any' -> passed at least one."""
    replicates = evaluation["replicates"]
    task_ids = replicates[0]["tasks"].keys()
    if mode == "all":
        return {t: all(r["tasks"][t] for r in replicates) for t in task_ids}
    if mode == "any":
        return {t: any(r["tasks"][t] for r in replicates) for t in task_ids}
    raise ValueError(mode)


def flip_table(baseline: dict, candidate: dict) -> tuple[list[str], list[str]]:
    """(fixed, regressed) task lists, judged conservatively:

    fixed     — failed every baseline replicate, passed every candidate replicate
    regressed — passed every baseline replicate, failed ANY candidate replicate
    """
    base_all = consensus(baseline, "all")
    base_any = consensus(baseline, "any")
    cand_all = consensus(candidate, "all")
    fixed = sorted(t for t in base_all if not base_any[t] and cand_all[t])
    regressed = sorted(t for t in base_all if base_all[t] and not cand_all[t])
    return fixed, regressed


def mcnemar_exact_p_ppm(n_fixed: int, n_broken: int) -> int:
    """Two-sided exact binomial sign test on discordant pairs, in ppm.

    Under H0 (no improvement) each discordant task flips either way with
    p = 1/2. Reported for transparency; the gate itself is the band rule —
    a 12-task suite rarely reaches significance, and pretending otherwise
    would be exactly the theater this project exists to avoid.
    """
    n = n_fixed + n_broken
    if n == 0:
        return 1_000_000
    k = min(n_fixed, n_broken)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return round(min(1.0, 2.0 * tail) * 1_000_000)


def rate_bp(passed: int, total: int) -> int:
    """Pass rate in basis points (10000 = 100%)."""
    if total == 0:
        return 0
    return round(passed * 10_000 / total)
