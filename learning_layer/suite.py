"""Frozen task suites.

A suite is a content-addressed document; its id is the freeze. A run cites
the suite id in every receipt, so "same frozen suite" is checkable, not a
promise. Tasks carry a ``category`` field used only by the mock simulator
(and for reporting) — the distiller never reads it (see docs/DESIGN.md,
"label hygiene").
"""

from __future__ import annotations

from learning_layer.store import Store, StoreError

SCHEMA = "suite/v1"


def make_task(name: str, fn_name: str, category: str, prompt: str, cases: list[dict]) -> dict:
    for case in cases:
        assert isinstance(case["args"], list), f"{name}: case args must be a list"
    return {
        "task_id": name,
        "name": name,
        "fn_name": fn_name,
        "category": category,
        "prompt": prompt,
        "cases": cases,
    }


def freeze_suite(store: Store, name: str, tasks: list[dict]) -> str:
    doc = {
        "schema": SCHEMA,
        "name": name,
        "task_count": len(tasks),
        "tasks": sorted(tasks, key=lambda t: t["task_id"]),
    }
    return store.put("suites", doc)


def load_suite(store: Store, ref: str) -> dict:
    """Load by content id / prefix, or by suite name."""
    try:
        return store.get("suites", ref)
    except StoreError:
        pass
    matches = [
        doc
        for doc in (store.get("suites", sid) for sid in store.list_ids("suites"))
        if doc.get("name") == ref
    ]
    if len(matches) == 1:
        return matches[0]
    raise StoreError(
        f"{'ambiguous' if matches else 'unknown'} suite {ref!r}"
        + (f" ({len(matches)} frozen versions — use the id)" if matches else "")
    )
