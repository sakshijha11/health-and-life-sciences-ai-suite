# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ADK plugins: input guardrails, tool policy, audit + metrics.

Registered once on the `App`, so they apply to every agent, model and tool
call of the workflow (plugins run before agent-level callbacks).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from . import guardrails, metrics
from .config import SETTINGS


# --------------------------------------------------------------------------- #
# Audit log (JSONL per session) - shared by plugins and workflow nodes
# --------------------------------------------------------------------------- #
class AuditLog:
    """Append-only JSONL audit trail, one file per ADK session."""

    def __init__(self, root: Path | None = None):
        self.root = root or SETTINGS.audit_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def path(self, session_id: str) -> Path:
        safe = "".join(c for c in session_id if c.isalnum() or c in "-_")[:64] or "unknown"
        return self.root / f"{safe}.jsonl"

    def write(self, session_id: str, kind: str, **data: Any) -> None:
        rec = {"ts": round(time.time(), 3), "session": session_id, "kind": kind, **data}
        line = json.dumps(rec, default=str, ensure_ascii=False)
        with self._lock, self.path(session_id).open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        metrics.APP.observe(rec)

    def read(self, session_id: str, limit: int = 500) -> list[dict[str, Any]]:
        p = self.path(session_id)
        if not p.is_file():
            return []
        lines = p.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(x) for x in lines if x.strip()]


AUDIT = AuditLog()


def _text_of(content: types.Content | None) -> str:
    if not content or not content.parts:
        return ""
    return "".join(p.text or "" for p in content.parts if getattr(p, "text", None))


def _is_resume(content: types.Content | None) -> bool:
    return bool(content and content.parts and any(p.function_response for p in content.parts))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Input guardrails
# --------------------------------------------------------------------------- #
class InputGuardrailPlugin(BasePlugin):
    """L1-L3 checks on every user message; refuses before any agent runs."""

    def __init__(self) -> None:
        super().__init__(name="input_guardrails")
        self._decisions: dict[str, guardrails.GuardDecision] = {}

    async def on_user_message_callback(
        self, *, invocation_context: InvocationContext, user_message: types.Content
    ) -> Optional[types.Content]:
        sid = invocation_context.session.id
        if _is_resume(user_message):  # HITL answer: validated by the workflow node
            AUDIT.write(sid, "hitl_response", invocation=invocation_context.invocation_id)
            return None
        text = _text_of(user_message)
        has_image = bool(invocation_context.session.state.get("image"))
        dec = await asyncio.to_thread(guardrails.check_input, text, has_image)
        self._decisions[invocation_context.invocation_id] = dec
        AUDIT.write(
            sid,
            "guardrail",
            invocation=invocation_context.invocation_id,
            input_sha256=sha256(text),
            input_chars=len(text),
            **dec.as_dict(),
        )
        if dec.allowed and dec.text != text:
            return types.Content(role="user", parts=[types.Part(text=dec.text)])
        return None

    async def before_run_callback(self, *, invocation_context: InvocationContext) -> Optional[types.Content]:
        dec = self._decisions.pop(invocation_context.invocation_id, None)
        if dec is not None and not dec.allowed:
            return types.Content(role="model", parts=[types.Part(text=dec.message)])
        return None


# --------------------------------------------------------------------------- #
# Tool policy (planner may only read skills; execution is the executor's job)
# --------------------------------------------------------------------------- #
ALLOWED_TOOLS = {"list_skills", "search_skills", "load_skill", "load_skill_resource"}
TOOL_BUDGET = 4  # skill-discovery calls per invocation; the catalog is already in the prompt


class ToolPolicyPlugin(BasePlugin):
    def __init__(self, allowed_skills: set[str]):
        super().__init__(name="tool_policy")
        self.allowed_skills = allowed_skills
        self._calls: dict[str, int] = {}

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> Optional[dict[str, Any]]:
        sid = tool_context.session.id
        inv = tool_context.invocation_id
        self._calls[inv] = self._calls.get(inv, 0) + 1
        if len(self._calls) > 256:
            self._calls = {inv: self._calls[inv]}
        reason = ""
        if tool.name not in ALLOWED_TOOLS:
            reason = f"tool '{tool.name}' is not allowed"
        elif self._calls[inv] > TOOL_BUDGET:
            reason = "tool budget exhausted; answer with the final JSON plan now"
        else:
            skill = tool_args.get("skill_name") or tool_args.get("name")
            if skill is not None and skill not in self.allowed_skills:
                reason = f"unknown skill '{str(skill)[:64]}'"
            for key in ("path", "resource_path", "file_path"):
                v = str(tool_args.get(key, ""))
                if v and (v.startswith("/") or ".." in Path(v).parts):
                    reason = "resource path must be relative to the skill folder"
                elif v and not v.startswith("references/"):
                    reason = "only references/ resources may be read"
        if reason:
            AUDIT.write(sid, "tool_blocked", tool=tool.name, reason=reason)
            return {"error": f"Blocked by policy: {reason}"}
        AUDIT.write(sid, "tool_call", tool=tool.name, args={k: str(v)[:120] for k, v in tool_args.items()})
        return None


# --------------------------------------------------------------------------- #
# Audit + metrics
# --------------------------------------------------------------------------- #
class AuditMetricsPlugin(BasePlugin):
    """Records agent/model lifecycle with latency and token usage."""

    def __init__(self) -> None:
        super().__init__(name="audit_metrics")
        self._t: dict[str, float] = {}
        self.metrics: dict[str, Any] = {"llm_calls": 0, "llm_seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0}

    async def before_run_callback(self, *, invocation_context: InvocationContext) -> Optional[types.Content]:
        self._t[f"run:{invocation_context.invocation_id}"] = time.perf_counter()
        AUDIT.write(invocation_context.session.id, "run_start", invocation=invocation_context.invocation_id)
        return None

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        t0 = self._t.pop(f"run:{invocation_context.invocation_id}", None)
        AUDIT.write(
            invocation_context.session.id,
            "run_end",
            invocation=invocation_context.invocation_id,
            duration_s=round(time.perf_counter() - t0, 3) if t0 else None,
        )

    async def on_run_error_callback(self, *, invocation_context: InvocationContext, error: Exception) -> None:
        AUDIT.write(invocation_context.session.id, "run_error", error=f"{type(error).__name__}: {error}"[:500])

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        self._t[f"llm:{callback_context.invocation_id}:{callback_context.agent_name}"] = time.perf_counter()
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        t0 = self._t.pop(f"llm:{callback_context.invocation_id}:{callback_context.agent_name}", None)
        dt = time.perf_counter() - t0 if t0 else 0.0
        usage = llm_response.usage_metadata
        pt = getattr(usage, "prompt_token_count", 0) or 0
        ct = getattr(usage, "candidates_token_count", 0) or 0
        self.metrics["llm_calls"] += 1
        self.metrics["llm_seconds"] += dt
        self.metrics["prompt_tokens"] += pt
        self.metrics["completion_tokens"] += ct
        AUDIT.write(
            callback_context.session.id,
            "llm_call",
            agent=callback_context.agent_name,
            model=llm_response.model_version,
            duration_s=round(dt, 3),
            prompt_tokens=pt,
            completion_tokens=ct,
            error=llm_response.error_code,
        )
        return None

    async def on_model_error_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest, error: Exception
    ) -> Optional[LlmResponse]:
        AUDIT.write(callback_context.session.id, "llm_error", agent=callback_context.agent_name, error=str(error)[:300])
        return None

    async def after_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext, result: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        AUDIT.write(tool_context.session.id, "tool_result", tool=tool.name, result_chars=len(json.dumps(result, default=str)))
        return None
