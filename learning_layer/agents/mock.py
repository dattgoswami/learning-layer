"""The deterministic frozen-model simulator.

WHAT THIS IS: a stand-in "frozen model" whose competence table lives in
demo_tasks.MOCK_SOLUTIONS. It writes real Python code (correct or buggy per
category), the checker really executes it, and injected skills change which
variant it writes — simulating a model whose behavior shifts when the right
instruction is present in its system prompt.

WHAT THIS PROVES: that the harness works — capture, distillation, the
variance-band gate, signed receipts, and clean-slate repro, with band width 0
because the whole path is deterministic (mirroring run-1's calibration
replicates).

WHAT THIS DOES NOT PROVE: that any real model improves. That claim needs the
Claude adapter (or another real harness) on a frozen suite. The README says
this in bold; keep it that way.

Skill-response contract:
- a skill with category "empty-input" fixes empty-input tasks
- a skill with category "off-by-one" fixes boundary tasks
- ONLY category "unicode-nfc" fixes the unicode tasks. The v1 distiller
  hypothesizes "unicode-decode" from the failure evidence — plausible and
  wrong — so the gate must REJECT it. That mismatch is deliberate: it is the
  demo's stand-in for the everyday failure where a distilled lesson sounds
  right and does not generalize.
- "hard" tasks are never fixed by any skill.
- "style-docstring" changes the code cosmetically (adds a docstring) but
  never the behavior — the band stays flat and the gate must REJECT it.
"""

from __future__ import annotations

from learning_layer.agents.base import Agent
from learning_layer.demo_tasks import MOCK_SOLUTIONS

_FIXABLE = {"empty-input", "off-by-one", "unicode-nfc"}


class MockCoder(Agent):
    name = "mock-coder"
    model_id = "mock-coder-v1"
    deterministic = True

    def propose(self, task: dict, system_prompt: str, skills: list[dict]) -> dict:
        entry = MOCK_SOLUTIONS.get(task["name"])
        if entry is None:
            raise KeyError(f"mock-coder has no solution entry for task {task['name']!r}")

        skill_categories = {s["category"] for s in skills}
        category = entry["category"]
        if category == "pass" or (category in _FIXABLE and category in skill_categories):
            code = entry["correct"]
        else:
            code = entry["buggy"] if entry["buggy"] is not None else entry["correct"]

        if "style-docstring" in skill_categories:
            code = _insert_docstring(code, task["fn_name"])

        raw = f"```python\n{code}```"
        # Deterministic synthetic usage so episodes are stable across runs.
        usage = {"input_tokens": len(system_prompt) // 4, "output_tokens": len(code) // 4}
        return {"code": code, "raw": raw, "usage": usage}


def _insert_docstring(code: str, fn_name: str) -> str:
    """Cosmetic-only effect of the spurious style skill: same behavior, new bytes."""
    lines = code.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.lstrip().startswith(f"def {fn_name}("):
            indent = " " * (len(line) - len(line.lstrip()) + 4)
            lines.insert(i + 1, f'{indent}"""Implements {fn_name} per specification."""\n')
            break
    return "".join(lines)
