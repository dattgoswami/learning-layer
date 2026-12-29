"""Bridges out of the loop: SFT export and transcript ingestion.

- export_sft: successful episodes -> chat-format JSONL (system/user/assistant)
  compatible with MLX-LM-style fine-tuning. The model-distillation half of the
  layer: skills deploy today, datasets accumulate for when weight access exists.
- ingest claude-code: a deployed stateless agent's session transcripts become
  episodes — capture for agents you don't control.
- ingest cl-agent: run-1 (cl_layer) episodes.jsonl files map into this store,
  so prior evidence lives in the same content-addressed world.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from learning_layer.agents.base import render_system_prompt
from learning_layer.registry import load_skills
from learning_layer.store import Store

_MAX_STEP_CHARS = 2000
_MAX_STEPS = 400


def export_sft(store: Store, out_path: str | Path) -> int:
    """Write completed episodes as {"messages": [...]} JSONL; returns count."""
    out = Path(out_path)
    prompts_by_policy: dict[str, str] = {}
    count = 0
    with out.open("w", encoding="utf-8") as fh:
        for episode_id in store.list_ids("episodes"):
            ep = store.get("episodes", episode_id)
            if ep["outcome"].get("status") != "completed" or ep.get("label") == "ingested":
                continue
            policy_id = ep["policy_id"]
            if policy_id not in prompts_by_policy:
                policy = store.get("policies", policy_id)
                prompts_by_policy[policy_id] = render_system_prompt(
                    policy["base_prompt"], load_skills(store, policy)
                )
            user = next((s["content"] for s in ep["steps"] if s["type"] == "user"), None)
            assistant = next((s["content"] for s in ep["steps"] if s["type"] == "assistant"), None)
            if not user or not assistant:
                continue
            fh.write(json.dumps({
                "messages": [
                    {"role": "system", "content": prompts_by_policy[policy_id]},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ]
            }, ensure_ascii=False) + "\n")
            count += 1
    return count


def ingest_claude_code(store: Store, path: str | Path, label: str = "unknown") -> str:
    """Convert one Claude Code session transcript (JSONL) into one episode."""
    path = Path(path)
    steps: list[dict] = []
    session_id, model_id, cwd = "unknown", "unknown", None
    input_tokens = output_tokens = 0

    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            session_id = rec.get("sessionId", session_id)
            cwd = rec.get("cwd", cwd)
            message = rec.get("message") or {}
            if isinstance(message, dict):
                model_id = message.get("model", model_id)
                usage = message.get("usage") or {}
                input_tokens += usage.get("input_tokens", 0) or 0
                output_tokens += usage.get("output_tokens", 0) or 0
            if rec.get("type") not in ("user", "assistant") or len(steps) >= _MAX_STEPS:
                continue
            role = rec["type"]
            content = message.get("content") if isinstance(message, dict) else message
            for text, kind in _flatten_content(role, content):
                if len(steps) < _MAX_STEPS:
                    steps.append({"type": kind, "content": text[:_MAX_STEP_CHARS]})

    episode = {
        "schema": "episode/v1",
        "run_id": "ingest",
        "cycle": 0,
        "label": "ingested",
        "replicate": 0,
        "suite_id": "external:claude-code",
        "task_id": f"session:{session_id[:8]}",
        "agent": "claude-code",
        "model_id": model_id,
        "policy_id": "external",
        "steps": steps or [{"type": "note", "content": f"empty or unparsed transcript: {path.name}"}],
        "outcome": {
            "status": label if label in ("completed", "failed") else "unknown",
            "passed": 0, "total": 0, "error": None, "cases": [],
        },
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, "wall_ms": 0},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tags": ["ingested", "claude-code"] + ([f"cwd:{cwd}"] if cwd else []),
    }
    return store.put("episodes", episode)


def _flatten_content(role: str, content) -> list[tuple[str, str]]:
    if isinstance(content, str):
        return [(content, role)] if content.strip() else []
    out: list[tuple[str, str]] = []
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and block.get("text", "").strip():
                out.append((block["text"], role))
            elif btype == "tool_use":
                out.append((f"[tool_use] {block.get('name', '?')}", "tool_use"))
            elif btype == "tool_result":
                inner = block.get("content")
                text = inner if isinstance(inner, str) else json.dumps(inner)[:200] if inner else ""
                out.append((f"[tool_result] {text}", "tool_result"))
    return out


def ingest_cl_agent(store: Store, path: str | Path) -> list[str]:
    """Map run-1 (cl_layer) episodes.jsonl records into this store's episodes."""
    ids: list[str] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            status = (rec.get("outcome") or {}).get("status", "unknown")
            episode = {
                "schema": "episode/v1",
                "run_id": rec.get("run_id", "cl-agent"),
                "cycle": 0,
                "label": "ingested",
                "replicate": 0,
                "suite_id": "external:cl-agent",
                "task_id": rec.get("task_id", "unknown"),
                "agent": rec.get("agent_surface", "cl-agent"),
                "model_id": rec.get("model", "unknown"),
                "policy_id": "external",
                "steps": [
                    {"type": "user", "content": (rec.get("task_description") or "")[:_MAX_STEP_CHARS]},
                    {"type": "note", "content": f"{len(rec.get('events') or [])} recorded events"},
                ],
                "outcome": {
                    "status": "completed" if status == "completed" else ("unknown" if status == "unknown" else "failed"),
                    "passed": 0, "total": 0, "error": None, "cases": [],
                },
                "usage": {"wall_ms": 0},
                "created_at": rec.get("ended_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "tags": ["ingested", "cl-agent", f"mode:{rec.get('mode', 'unknown')}"],
            }
            ids.append(store.put("episodes", episode))
    return ids
