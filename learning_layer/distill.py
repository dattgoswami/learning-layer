"""Deterministic skill distillation (v1).

Mines failed training episodes for recurring failure shapes and proposes at
most ONE candidate skill per cycle — the gate decides its fate. Rules are
deterministic and auditable on purpose (run-1's discipline: rule-based
distillation before LLM synthesis; an LLM distiller is a v2 concern).

Label hygiene: this module never reads a task's ``category`` field. It works
only from checker evidence — failing args, expected vs got, exception names.
The distiller must be able to be WRONG (see the unicode cluster: the evidence
supports more than one hypothesis, and v1 picks a plausible one; whether it
generalizes is the gate's call, not the distiller's).
"""

from __future__ import annotations

import ast
import time

MIN_SUPPORT = 2

SKILL_TEMPLATES = {
    "empty-input": {
        "name": "empty-input-guard",
        "category": "empty-input",
        "text": (
            "Before the main logic of any function that consumes a sequence or "
            "string, handle the empty case explicitly and return the "
            "type-appropriate result the specification asks for (None, '', [], "
            "0, or the provided default). Never index, slice into, or reduce "
            "(min/max/split) a possibly-empty input without that guard: xs[0], "
            "xs[-1], min(xs), and s.split()[0] all raise on empty input."
        ),
    },
    "off-by-one": {
        "name": "boundary-off-by-one",
        "category": "off-by-one",
        "text": (
            "When building ranges or slicing near a boundary, derive the "
            "endpoints from the specification and verify them against a "
            "2-3 element example before finalizing. Known traps: range(a, b) "
            "excludes b — use b + 1 (or b - 1 with a negative step) for "
            "inclusive ranges; xs[-n:] and xs[:-n] flip meaning at n == 0 "
            "(negative zero is zero), so branch on n == 0 explicitly."
        ),
    },
    "unicode": {
        # Plausible hypothesis from the evidence; v1 has no way to know the
        # real fix is NFC normalization. The gate exists for exactly this.
        "name": "unicode-decode-hygiene",
        "category": "unicode-decode",
        "text": (
            "When text may arrive as bytes or in mixed encodings, decode "
            "explicitly at the boundary with .decode('utf-8') instead of "
            "relying on implicit conversion, and only compare or measure text "
            "after decoding."
        ),
    },
}

FALLBACK_TEMPLATE = {
    "name": "docstring-first",
    "category": "style-docstring",
    "text": (
        "Start every function with a one-line docstring stating the contract "
        "(inputs, output, edge behavior) before writing the logic."
    ),
}

SCHEMA = "skill/v1"


def classify_failure(case: dict) -> str:
    """Map one failing checker case to a failure cluster. Priority order matters."""
    args = case.get("args") or ""
    if "[]" in args or "''" in args or '""' in args:
        return "empty-input"
    if _is_boundary_shape(case.get("expected"), case.get("got")):
        return "off-by-one"
    if any(ord(ch) > 127 for ch in args):
        return "unicode"
    return "other"


def _is_boundary_shape(expected_repr, got_repr) -> bool:
    expected = _safe_eval(expected_repr)
    got = _safe_eval(got_repr)
    if expected is None or got is None:
        return False
    if not isinstance(expected, (list, str)) or type(expected) is not type(got):
        return False
    if expected == got:
        return False
    short, long_ = (expected, got) if len(expected) <= len(got) else (got, expected)
    return long_[: len(short)] == short or (len(short) > 0 and long_[-len(short):] == short) or short == type(short)()


def _safe_eval(text):
    if not isinstance(text, str):
        return None
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def cluster_failures(episodes: list[dict]) -> dict[str, list[str]]:
    """Group failed episodes by first matching rule (rule priority over case order)."""
    clusters: dict[str, list[str]] = {}
    for ep in episodes:
        outcome = ep["outcome"]
        if outcome["status"] == "completed":
            continue
        failing = [c for c in outcome.get("cases", []) if not c["ok"]]
        name = "other"
        if failing:
            hits = {classify_failure(c) for c in failing}
            for rule in ("empty-input", "off-by-one", "unicode", "other"):
                if rule in hits:
                    name = rule
                    break
        clusters.setdefault(name, []).append(ep.get("episode_id") or ep["task_id"])
    return clusters


def distill(episodes: list[dict], excluded_categories: frozenset | set = frozenset()) -> dict:
    """Propose at most one candidate skill from this cycle's training episodes."""
    clusters = cluster_failures(episodes)
    cluster_report = [
        {"cluster": name, "support": len(ids), "episodes": ids}
        for name, ids in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]

    for entry in cluster_report:
        template = SKILL_TEMPLATES.get(entry["cluster"])
        if template is None or entry["support"] < MIN_SUPPORT:
            continue
        if template["category"] in excluded_categories:
            continue
        return {
            "skill": _skill_doc(template, entry["episodes"], entry["support"], "high"),
            "clusters": cluster_report,
            "note": f"cluster {entry['cluster']!r} (support {entry['support']}) -> {template['name']}",
        }

    if not any(ep["outcome"]["status"] != "completed" for ep in episodes):
        return {"skill": None, "clusters": cluster_report, "note": "no failures to distill"}

    if FALLBACK_TEMPLATE["category"] in excluded_categories:
        return {
            "skill": None,
            "clusters": cluster_report,
            "note": "no unaddressed cluster meets min support; fallback already rejected",
        }
    provenance = [ep.get("episode_id") or ep["task_id"] for ep in episodes if ep["outcome"]["status"] == "completed"][:3]
    return {
        "skill": _skill_doc(FALLBACK_TEMPLATE, provenance, 0, "low"),
        "clusters": cluster_report,
        "note": "no unaddressed cluster meets min support; proposing low-confidence style skill",
    }


def _skill_doc(template: dict, episode_ids: list[str], support: int, confidence: str) -> dict:
    return {
        "schema": SCHEMA,
        "name": template["name"],
        "category": template["category"],
        "text": template["text"],
        "origin": "distill/heuristic-v1",
        "confidence": confidence,
        "provenance": {"support": support, "episodes": episode_ids},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
