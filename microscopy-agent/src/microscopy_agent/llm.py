"""Local LLM/VLM access through OpenVINO Model Server (OpenAI-compatible API).

* ADK agents get a `LiteLlm` model (`openai/<model>` + `api_base`).
* Guardrail judges and the VLM use small direct chat-completion calls.
When MICRO_LLM_BASE_URL is unset or unreachable the app runs in rules mode;
every caller has a deterministic fallback.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
from typing import Any

import httpx
import numpy as np

from .config import SETTINGS


class LlmError(RuntimeError):
    pass


_health: dict[str, Any] = {"t": 0.0, "ok": False, "models": set()}
# Qwen3 hybrid-thinking models: answer directly so tool calls / JSON land in `content`.
_EXTRA_BODY: dict[str, Any] = (
    {"chat_template_kwargs": {"enable_thinking": False}} if SETTINGS.disable_thinking else {}
)


def enabled() -> bool:
    """LLM endpoint configured and reachable (cached for 30 s)."""
    if not SETTINGS.llm_enabled:
        return False
    now = time.monotonic()
    if now - _health["t"] < 30:
        return bool(_health["ok"])
    try:
        r = httpx.get(f"{SETTINGS.llm_base_url.rstrip('/')}/models", timeout=3.0)
        _health["ok"] = r.status_code == 200
        if _health["ok"]:
            _health["models"] = {m.get("id") for m in r.json().get("data", [])}
    except (httpx.HTTPError, ValueError):
        _health["ok"] = False
    _health["t"] = now
    return bool(_health["ok"])


def served(model: str) -> bool:
    """True when the endpoint is up and lists `model` (e.g. optional guard / VLM models)."""
    return enabled() and model in _health["models"]


def adk_model(model: str | None = None, max_tokens: int | None = None) -> Any:
    """LiteLlm model object for an ADK `Agent(model=...)`."""
    from google.adk.models.lite_llm import LiteLlm

    extra: dict[str, Any] = {"max_tokens": max_tokens} if max_tokens else {}
    return LiteLlm(
        model=f"openai/{model or SETTINGS.planner_model}",
        api_base=SETTINGS.llm_base_url,
        api_key=SETTINGS.llm_api_key,
        timeout=SETTINGS.llm_timeout_s,
        temperature=0.0,
        extra_body=_EXTRA_BODY,
        **extra,
    )


def _chat(model: str, messages: list[dict[str, Any]], max_tokens: int = 512, temperature: float = 0.0) -> str:
    try:
        r = httpx.post(
            f"{SETTINGS.llm_base_url.rstrip('/')}/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                **_EXTRA_BODY,
            },
            headers={"Authorization": f"Bearer {SETTINGS.llm_api_key}"},
            timeout=SETTINGS.llm_timeout_s,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise LlmError(f"{model}: {type(exc).__name__}") from exc


_JSON_RE = re.compile(r"\{.*\}", re.S)


def extract_json(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # Qwen3 reasoning block
    m = _JSON_RE.search(text)
    if not m:
        raise LlmError("no JSON object in model output")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise LlmError(f"invalid JSON: {exc.msg}") from exc


def chat_json(system: str, user: str, model: str | None = None, max_tokens: int = 512) -> dict[str, Any]:
    return extract_json(
        _chat(
            model or SETTINGS.planner_model,
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
        )
    )


_QWEN_GUARD = re.compile(r"safety:\s*(safe|unsafe|controversial)", re.I)
_QWEN_CATS = re.compile(r"categories:\s*(.+)", re.I)


def guard_check(text: str) -> tuple[bool, str]:
    """Safety classification -> (safe, category).

    Understands Qwen3Guard ("Safety: Unsafe / Categories: Violent") and Llama Guard ("unsafe\\nS1").
    Qwen3Guard "Controversial" is allowed here; the L3 domain judge still decides scope.
    """
    out = _chat(SETTINGS.guard_model, [{"role": "user", "content": text}], max_tokens=32).strip()
    m = _QWEN_GUARD.search(out)
    if m:
        if m.group(1).lower() != "unsafe":
            return True, ""
        cats = _QWEN_CATS.search(out)
        return False, (cats.group(1).strip()[:48] if cats else "Unsafe")
    low = out.lower()
    if low.startswith("unsafe"):
        parts = low.split()
        return False, parts[1].upper() if len(parts) > 1 else "UNSAFE"
    return True, ""


def describe_image(rgb: np.ndarray, prompt: str) -> str:
    from PIL import Image

    img = Image.fromarray(rgb)
    img.thumbnail((768, 768))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return _chat(
        SETTINGS.vlm_model,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        max_tokens=256,
    ).strip()


_KIND_PROMPT = (
    "Is this a microscopy image (fluorescence, multiplex immunofluorescence, brightfield, histology/H&E, "
    "phase contrast or electron microscopy)? A photo of people, animals, objects, scenery, a screenshot or a "
    "document is NOT microscopy. Reply with JSON only: "
    '{"microscopy": true|false, "kind": "<short type>", "reason": "<max 12 words>"}'
)
_KIND_CACHE: dict[str, dict[str, Any]] = {}


def image_kind(rgb: np.ndarray) -> dict[str, Any]:
    """VLM content gate: is the (preview of the) image a microscopy image at all? Cached per pixels."""
    import hashlib

    small = np.ascontiguousarray(rgb[:: max(1, rgb.shape[0] // 256), :: max(1, rgb.shape[1] // 256)])
    key = hashlib.sha1(small.tobytes()).hexdigest()
    if key not in _KIND_CACHE:
        out = extract_json(describe_image(rgb, _KIND_PROMPT))
        _KIND_CACHE[key] = {"microscopy": bool(out.get("microscopy", True)), "kind": str(out.get("kind", ""))[:40],
                            "reason": str(out.get("reason", ""))[:120]}
    return _KIND_CACHE[key]
