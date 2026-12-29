"""Claude agent: the real-model path.

Uses the official Anthropic SDK. Requires credentials (ANTHROPIC_API_KEY or
an `ant auth login` profile) and `pip install anthropic`.

Frozen-model discipline: the receipt cites model_id; keep it pinned for a
whole run. Claude is not deterministic (current Opus models accept no
sampling parameters), so run k >= 3 calibration replicates — the variance
band exists precisely so real-model noise cannot masquerade as lift.
"""

from __future__ import annotations

from learning_layer.agents.base import Agent, extract_code

DEFAULT_MODEL = "claude-opus-4-8"

# One function per response — deliberately short output, hence the low cap.
MAX_TOKENS = 4096


class ClaudeCoder(Agent):
    name = "claude"
    deterministic = False

    def __init__(self, model_id: str = DEFAULT_MODEL):
        self.model_id = model_id
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "the claude agent needs the anthropic SDK: pip install 'learning-layer[claude]'"
            ) from exc
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()

    def propose(self, task: dict, system_prompt: str, skills: list[dict]) -> dict:
        response = self._client.messages.create(
            model=self.model_id,
            max_tokens=MAX_TOKENS,
            thinking={"type": "adaptive"},
            system=system_prompt,
            messages=[{"role": "user", "content": task["prompt"]}],
        )
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        if response.stop_reason == "refusal":
            return {"code": "", "raw": "[refusal]", "usage": usage}
        text = "".join(b.text for b in response.content if b.type == "text")
        return {"code": extract_code(text), "raw": text, "usage": usage}
