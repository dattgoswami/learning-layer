"""Agent interface: the frozen model under evaluation.

An agent proposes code for a task given a system prompt (base prompt +
promoted/candidate skills). The loop never mutates the agent — all learning
lives in the policy layer, which is exactly the deployment story for
stateless agents: redeploy the prompt, not the weights.
"""

from __future__ import annotations

import re

BASE_PROMPT = """\
You are a careful senior Python engineer. Implement exactly one Python \
function matching the specification below.

Rules:
- Return a single ```python code block containing only the function \
definition (plus any imports it needs).
- No tests, no example usage, no print statements.
- Standard library only."""

SKILLS_HEADER = (
    "\n\n## Learned skills (eval-gated)\n"
    "These were distilled from prior episodes and promoted through an "
    "evaluation gate. Apply them.\n"
)


def render_system_prompt(base_prompt: str, skills: list[dict]) -> str:
    if not skills:
        return base_prompt
    parts = [base_prompt, SKILLS_HEADER]
    for skill in skills:
        parts.append(f"\n### {skill['name']}\n{skill['text']}\n")
    return "".join(parts)


_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    match = _FENCE.search(text)
    return (match.group(1) if match else text).strip() + "\n"


class Agent:
    name: str = "base"
    model_id: str = "none"
    deterministic: bool = False

    def propose(self, task: dict, system_prompt: str, skills: list[dict]) -> dict:
        """Return {"code": str, "raw": str, "usage": {...}} for the task."""
        raise NotImplementedError


def get_agent(name: str, model_id: str | None = None) -> Agent:
    if name in ("mock", "mock-coder"):
        from learning_layer.agents.mock import MockCoder

        return MockCoder()
    if name == "claude":
        from learning_layer.agents.claude_adapter import ClaudeCoder

        return ClaudeCoder(model_id) if model_id else ClaudeCoder()
    raise ValueError(f"unknown agent {name!r} (expected 'mock' or 'claude')")
