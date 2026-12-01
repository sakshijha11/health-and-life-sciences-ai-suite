# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Command-line driver for the ADK app (also used by tests and the benchmark).

    python -m microscopy_agent.cli --image <path> "count the cells"
    python -m microscopy_agent.cli --image tonsil.ome.zarr --approve --channels 0,1,2 "classify and measure"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from google.genai import types

from . import guardrails, probe
from .app import APP_NAME, build_runner

HITL_NAME = "adk_request_input"


def image_state(path: Path) -> dict[str, Any]:
    fmt = guardrails.sniff_format(path)
    if fmt == "zip":
        raise guardrails.UploadRejected("pass the extracted OME-Zarr folder on the CLI")
    return {"path": str(path.resolve()), "format": fmt, "name": path.name, "info": probe.probe(path, fmt)}


async def converse(
    runner: Any,
    user_id: str,
    session_id: str,
    text: str,
    answers: dict[str, Any] | None = None,
    on_event: Any = None,
) -> dict[str, Any]:
    """Send one message and auto-answer HITL requests from `answers` (kind -> response)."""
    answers = answers or {}
    msg = types.Content(role="user", parts=[types.Part(text=text)])
    result: dict[str, Any] = {"events": [], "final": None, "message": "", "interrupts": []}
    while msg is not None:
        pending: list[tuple[str, dict[str, Any]]] = []
        async for ev in runner.run_async(user_id=user_id, session_id=session_id, new_message=msg):
            out = getattr(ev, "output", None)
            ev_text = "".join(p.text or "" for p in (ev.content.parts or [])) if ev.content else ""
            if isinstance(out, dict) and "type" in out:
                result["events"].append(out)
                if out["type"] == "final":
                    result["final"] = out
                    result["message"] = ev_text or result["message"]
                if on_event:
                    on_event(out)
            elif ev_text and ev.author != "user" and not getattr(ev, "partial", False):
                result["message"] = ev_text  # e.g. guardrail refusal from before_run_callback
            for p in ev.content.parts if ev.content and ev.content.parts else []:
                if p.function_call and p.function_call.name == HITL_NAME:
                    args = dict(p.function_call.args or {})
                    pending.append((p.function_call.id, args))
        msg = None
        if pending:
            parts = []
            for fid, args in pending:
                kind = (args.get("payload") or {}).get("kind", "")
                result["interrupts"].append({"id": fid, "kind": kind, "message": args.get("message")})
                if kind not in answers:
                    result["waiting"] = {"id": fid, **args}
                    return result
                ans = answers[kind](args) if callable(answers[kind]) else answers[kind]
                parts.append(types.Part(function_response=types.FunctionResponse(id=fid, name=HITL_NAME, response=ans)))
            msg = types.Content(role="user", parts=parts)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Microscopy agent CLI")
    ap.add_argument("text")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--approve", action="store_true", help="require + auto-grant plan approval")
    ap.add_argument("--channels", help="answer for the channel prompt, e.g. 0,1,2")
    ap.add_argument("--memory", action="store_true", help="use the persistent sqlite session store")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    async def run() -> dict[str, Any]:
        runner = build_runner(persistent=a.memory)
        state: dict[str, Any] = {"require_approval": a.approve}
        if a.image:
            state["image"] = image_state(a.image)
        s = await runner.session_service.create_session(app_name=APP_NAME, user_id="cli", state=state)
        answers: dict[str, Any] = {"approval": {"approved": True}}
        if a.channels:
            chans = [int(c) if c.isdigit() else c for c in a.channels.split(",")]
            answers["channel_mapping"] = {"channel_mapping": {"strategy": "rgb" if len(chans) > 1 else "grayscale", "channels": chans}}
        t0 = time.perf_counter()

        def show(ev: dict[str, Any]) -> None:
            if a.json:
                return
            t = ev["type"]
            if t == "intent":
                print(f"[intent] {ev['intent']['task']} ({ev['note']})")
            elif t == "plan":
                print(f"[plan] {ev['graph']['source']}: " + " -> ".join(n["skill"] for n in ev["graph"]["nodes"]))
                for at in ev["attempts"]:
                    if at["errors"]:
                        print(f"   attempt {at.get('attempt', at['source'])}: {at['errors'][:3]}")
            elif t == "step":
                print(f"[step] {ev['node_id']:<12} {ev['status']:<8} {ev['duration_s']:>7.2f}s  {'; '.join(ev['notes'][-1:])}")

        res = await converse(runner, "cli", s.id, a.text, answers, show)
        res["wall_s"] = round(time.perf_counter() - t0, 2)
        return res

    res = asyncio.run(run())
    if a.json:
        print(json.dumps(res, default=str, indent=1))
    else:
        if res.get("waiting"):
            print("[waiting for input]", res["waiting"].get("message"))
        print(f"\n{res['message']}\n[final] {json.dumps(res['final'], default=str)[:400]}\n[wall] {res['wall_s']} s")
    return 0 if res.get("final") else 1


if __name__ == "__main__":
    sys.exit(main())
