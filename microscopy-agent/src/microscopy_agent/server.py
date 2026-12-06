"""FastAPI service: uploads (L0 guardrails), chat over SSE, HITL resume, artifacts.

Single-user local deployment: binds to 127.0.0.1 by default and serves the
built UI from ui/dist on the same origin. Put an authenticating reverse proxy
in front before exposing it on a network.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.adk.events import Event as AdkEvent
from google.adk.events.event_actions import EventActions
from google.genai import types
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from . import __version__, gst_engine, guardrails, llm, metrics, models, probe
from .app import APP_NAME, build_runner, registry
from .config import APP_ROOT, SETTINGS
from .plan import PipelinePlan
from .plugins import AUDIT
from .validator import describe, repair, validate
from .workflow import MEMORY

USER = "local"
HITL_NAME = "adk_request_input"
AGENT_AUTHORS = {"intent_agent", "planner_agent", "reporter_agent"}
_SID = re.compile(r"^[0-9a-f-]{36}$")
_RUN = re.compile(r"^[0-9a-f]{12}$")
_FILE_TYPES = {".png": "image/png", ".csv": "text/csv", ".json": "application/json", ".zip": "application/zip",
               ".webp": "image/webp", ".mp4": "video/mp4"}

_state: dict[str, Any] = {}
_locks: dict[str, asyncio.Lock] = {}
_pending: dict[str, dict[str, Any]] = {}  # session -> open HITL request
_RUN_SLOTS = asyncio.Semaphore(2)  # analysis is CPU heavy; cap concurrent runs


@asynccontextmanager
async def lifespan(_: FastAPI):
    for d in (SETTINGS.uploads_dir, SETTINGS.runs_dir, SETTINGS.audit_dir):
        d.mkdir(parents=True, exist_ok=True)
    _state["runner"] = build_runner(persistent=True)
    metrics.start()
    yield
    metrics.stop()


app = FastAPI(title="Microscopy Agent", version=__version__, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(SETTINGS.allowed_origins),
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    )
    return resp


def _runner():
    return _state["runner"]


async def _session(sid: str):
    if not _SID.match(sid):
        raise HTTPException(404, "session not found")
    s = await _runner().session_service.get_session(app_name=APP_NAME, user_id=USER, session_id=sid)
    if s is None:
        raise HTTPException(404, "session not found")
    return s


async def _set_state(sid: str, delta: dict[str, Any]) -> None:
    s = await _session(sid)
    ev = AdkEvent(invocation_id=f"e-api-{uuid.uuid4().hex[:8]}", author="user", actions=EventActions(state_delta=delta))
    await _runner().session_service.append_event(s, ev)


def _public_image(img: dict[str, Any] | None) -> dict[str, Any] | None:
    return {k: v for k, v in img.items() if k != "path"} if img else None


# --------------------------------------------------------------------------- #
# Meta
# --------------------------------------------------------------------------- #
@app.get("/api/health")
async def health() -> dict[str, Any]:
    on = await asyncio.to_thread(llm.enabled)
    return {
        "version": __version__,
        "mode": "llm" if on else "rules",
        "llm": {"base_url_set": SETTINGS.llm_enabled, "reachable": on, "planner": SETTINGS.planner_model,
                "guard_served": on and llm.served(SETTINGS.guard_model), "vlm_served": on and llm.served(SETTINGS.vlm_model)},
        "skills": len(registry().skills),
        "engine": await asyncio.to_thread(gst_engine.status),
    }


@app.get("/api/skills")
async def skills() -> list[dict[str, Any]]:
    return registry().catalog(include_planned=True)


@app.get("/api/models")
async def model_status() -> Any:
    return models.status()


# --------------------------------------------------------------------------- #
# Metrics (HLS metrics-collector contract + app KPIs)
# --------------------------------------------------------------------------- #
@app.get("/api/metrics")
async def system_metrics(points: int = 120) -> dict[str, Any]:
    return await asyncio.to_thread(metrics.system_metrics, points)


@app.get("/api/platform-info")
async def platform_info() -> dict[str, Any]:
    return await asyncio.to_thread(metrics.platform_info)


@app.get("/api/metrics/app")
async def app_metrics() -> dict[str, Any]:
    return metrics.APP.snapshot()


# --------------------------------------------------------------------------- #
# Sessions + upload
# --------------------------------------------------------------------------- #
class SessionIn(BaseModel):
    require_approval: bool = True
    review_results: bool = False  # ask "are these results acceptable?" after each run (UI turns it on)


@app.post("/api/sessions")
async def create_session(body: SessionIn) -> dict[str, Any]:
    flags = {"require_approval": body.require_approval, "review_results": body.review_results}
    s = await _runner().session_service.create_session(app_name=APP_NAME, user_id=USER, state=flags)
    return {"id": s.id, **flags}


@app.get("/api/sessions/{sid}")
async def get_session(sid: str) -> dict[str, Any]:
    s = await _session(sid)
    return {
        "id": s.id,
        "image": _public_image(s.state.get("image")),
        "require_approval": s.state.get("require_approval", True),
        "review_results": s.state.get("review_results", False),
        "last_run_id": s.state.get("last_run_id"),
        "pending": _pending.get(sid),
    }


class SessionPatch(BaseModel):
    require_approval: bool | None = None
    review_results: bool | None = None


@app.patch("/api/sessions/{sid}")
async def update_session(sid: str, body: SessionPatch) -> dict[str, Any]:
    flags = body.model_dump(exclude_none=True)
    if flags:
        await _set_state(sid, flags)
    s = await _session(sid)
    return {"id": sid, "require_approval": s.state.get("require_approval", True),
            "review_results": s.state.get("review_results", False)}


@app.post("/api/sessions/{sid}/upload")
async def upload(sid: str, request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    await _session(sid)
    limit = SETTINGS.max_upload_mb * 1024 * 1024
    declared = int(request.headers.get("content-length", "0") or 0)
    if declared > limit + 1024 * 1024:
        raise HTTPException(413, f"upload exceeds {SETTINGS.max_upload_mb} MB")
    try:
        name = guardrails.safe_filename(file.filename or "")
        root = SETTINGS.uploads_dir / sid
        dest_dir = guardrails.confine(root / uuid.uuid4().hex[:8], SETTINGS.uploads_dir)
        dest_dir.mkdir(parents=True)
        dest = dest_dir / name
        h, size = hashlib.sha256(), 0
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise guardrails.UploadRejected(f"upload exceeds {SETTINGS.max_upload_mb} MB")
                h.update(chunk)
                out.write(chunk)
        fmt = guardrails.sniff_format(dest)
        path = dest
        if fmt == "zip":
            path = await asyncio.to_thread(guardrails.safe_extract_zarr_zip, dest, dest_dir)
            dest.unlink()
            fmt = guardrails.sniff_format(path)
        info = await asyncio.to_thread(probe.probe, path, fmt)
    except guardrails.UploadRejected as exc:
        AUDIT.write(sid, "upload_rejected", filename=guardrails.quote_untrusted(file.filename or ""), reason=str(exc))
        if "dest_dir" in locals():
            shutil.rmtree(dest_dir, ignore_errors=True)
        raise HTTPException(400, str(exc)) from None
    except Exception as exc:  # noqa: BLE001 - corrupt files must not leak internals
        AUDIT.write(sid, "upload_rejected", filename=guardrails.quote_untrusted(file.filename or ""), reason=type(exc).__name__)
        if "dest_dir" in locals():
            shutil.rmtree(dest_dir, ignore_errors=True)
        raise HTTPException(400, "could not read the image (corrupt or unsupported)") from None
    img = {"path": str(path), "format": fmt, "name": name, "size_bytes": size, "sha256": h.hexdigest(), "info": info}
    await _set_state(sid, {"image": img})
    AUDIT.write(sid, "upload", name=name, format=fmt, size_bytes=size, sha256=img["sha256"], info=info)
    return _public_image(img)


# --------------------------------------------------------------------------- #
# Chat (SSE)
# --------------------------------------------------------------------------- #
class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=SETTINGS.max_prompt_chars * 2)


class ResumeIn(BaseModel):
    interrupt_id: str = Field(max_length=80)
    response: dict[str, Any]


def _sse(kind: str, data: dict[str, Any]) -> dict[str, str]:
    return {"event": kind, "data": json.dumps(data, default=str)}


async def _drive(sid: str, msg: types.Content) -> AsyncIterator[dict[str, str]]:
    lock = _locks.setdefault(sid, asyncio.Lock())
    if lock.locked():
        yield _sse("error", {"message": "This session is busy; wait for the current request to finish."})
        return
    async with lock, _RUN_SLOTS:
        _pending.pop(sid, None)
        try:
            async for ev in _runner().run_async(user_id=USER, session_id=sid, new_message=msg):
                if getattr(ev, "partial", False):
                    continue
                parts = ev.content.parts if ev.content and ev.content.parts else []
                text = "".join(p.text or "" for p in parts if p.text and not p.thought)
                out = getattr(ev, "output", None)
                if isinstance(out, dict) and "type" in out:
                    if out["type"] == "final":
                        out = {**out, "message": text or out.get("message", "")}
                    yield _sse(out["type"], out)
                    continue
                for p in parts:
                    if p.function_call and p.function_call.name == HITL_NAME:
                        args = dict(p.function_call.args or {})
                        req = {"id": p.function_call.id, "message": args.get("message", ""), "payload": args.get("payload", {})}
                        _pending[sid] = req
                        yield _sse("input_request", req)
                if text and ev.author not in AGENT_AUTHORS and ev.author != "user" and out is None:
                    yield _sse("message", {"message": text, "author": ev.author})
        except Exception as exc:  # noqa: BLE001
            AUDIT.write(sid, "api_error", error=f"{type(exc).__name__}: {str(exc)[:300]}")
            yield _sse("error", {"message": "The request failed. See the audit log for details."})
        yield _sse("done", {"pending": _pending.get(sid) is not None})


@app.post("/api/sessions/{sid}/messages")
async def post_message(sid: str, body: MessageIn) -> EventSourceResponse:
    await _session(sid)
    msg = types.Content(role="user", parts=[types.Part(text=body.text)])
    return EventSourceResponse(_drive(sid, msg))


@app.post("/api/sessions/{sid}/resume")
async def resume(sid: str, body: ResumeIn) -> EventSourceResponse:
    await _session(sid)
    pend = _pending.get(sid)
    if not pend or pend["id"] != body.interrupt_id:
        raise HTTPException(409, "no matching pending request")
    if len(json.dumps(body.response)) > 10_000:
        raise HTTPException(413, "response too large")
    part = types.Part(function_response=types.FunctionResponse(id=body.interrupt_id, name=HITL_NAME, response=body.response))
    return EventSourceResponse(_drive(sid, types.Content(role="user", parts=[part])))


# --------------------------------------------------------------------------- #
# Artifacts, audit, workflows
# --------------------------------------------------------------------------- #
@app.get("/api/sessions/{sid}/runs/{run_id}/files/{rel:path}")
async def run_file(sid: str, run_id: str, rel: str) -> FileResponse:
    await _session(sid)
    if not _RUN.match(run_id) or not any(
        r.get("kind") == "pipeline_start" and r.get("run_id") == run_id for r in AUDIT.read(sid, limit=5000)
    ):
        raise HTTPException(404, "run not found")
    try:
        path = guardrails.confine(SETTINGS.runs_dir / run_id / rel, SETTINGS.runs_dir / run_id)
    except guardrails.UploadRejected:
        raise HTTPException(404, "file not found") from None
    if path.suffix.lower() not in _FILE_TYPES or not path.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(path, media_type=_FILE_TYPES[path.suffix.lower()], filename=path.name)


@app.get("/api/sessions/{sid}/audit")
async def audit(sid: str, limit: int = 500) -> list[dict[str, Any]]:
    await _session(sid)
    return AUDIT.read(sid, limit=max(1, min(limit, 5000)))


class WorkflowIn(BaseModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[\w\- ]+$")
    description: str = Field("", max_length=300)
    plan: dict[str, Any]
    image_format: str | None = None


@app.get("/api/workflows")
async def list_workflows() -> list[dict[str, Any]]:
    return MEMORY.list_saved()


@app.post("/api/workflows")
async def save_workflow(body: WorkflowIn) -> dict[str, Any]:
    try:
        plan = PipelinePlan(**{**body.plan, "source": "manual"})
        plan = repair(plan, registry(), body.image_format)
    except Exception as exc:  # noqa: BLE001 - user-authored JSON
        raise HTTPException(400, f"invalid plan: {str(exc)[:300]}") from None
    errs = validate(plan, registry(), body.image_format)
    if errs:
        raise HTTPException(400, {"errors": errs[:20]})
    try:
        MEMORY.save(body.name, plan, body.description)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return {"saved": body.name, "graph": describe(plan)}


@app.delete("/api/workflows/{name}")
async def delete_workflow(name: str) -> dict[str, Any]:
    if not MEMORY.delete(name):
        raise HTTPException(404, "workflow not found")
    return {"deleted": name}


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)


_UI = APP_ROOT / "ui" / "dist"
if _UI.is_dir():
    app.mount("/", StaticFiles(directory=_UI, html=True), name="ui")


def main() -> None:
    import argparse
    import logging

    import uvicorn

    class _NoMetricsPolls(logging.Filter):  # the UI polls /api/metrics every 2 s
        def filter(self, record: logging.LogRecord) -> bool:
            return "/api/metrics" not in record.getMessage()

    logging.getLogger("uvicorn.access").addFilter(_NoMetricsPolls())
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
