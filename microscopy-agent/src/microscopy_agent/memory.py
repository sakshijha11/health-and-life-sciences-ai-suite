# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflow memory and saved/manual workflows.

* Every successful run stores its plan as a template keyed by an intent
  signature (task + format + flags). The planner reuses the best match as a
  few-shot example (LLM mode) or directly (rules mode, `source="memory"`).
* Users can save a plan under a name and run it again ("run workflow X");
  manual workflows can also be authored as JSON and loaded the same way.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from .config import SETTINGS
from .plan import IntentSpec, PipelinePlan

_LOCK = threading.Lock()
_MAX_TEMPLATES = 200


def signature(intent: IntentSpec, fmt: str) -> str:
    flags = [
        "m" if intent.wants_measurements else "",
        "mono" if intent.monolithic else "",
        "nom" if intent.skip_measurements else "",
        f"b={intent.detection_backend}" if intent.detection_backend else "",
        "d" if intent.describe_image else "",
    ]
    return "|".join([intent.task, fmt, *[f for f in flags if f]])


class WorkflowMemory:
    def __init__(self, path: Path | None = None):
        self.path = path or SETTINGS.memory_file
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"templates": {}, "saved": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"templates": {}, "saved": {}}
        data.setdefault("templates", {})
        data.setdefault("saved", {})
        return data

    def _write(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    # -- automatic templates ------------------------------------------------
    def remember(self, intent: IntentSpec, fmt: str, plan: PipelinePlan, duration_s: float) -> None:
        sig = signature(intent, fmt)
        with _LOCK:
            data = self._read()
            entry = data["templates"].get(sig, {"uses": 0})
            entry.update(
                plan=plan.model_dump(exclude={"plan_id", "notes"}),
                uses=entry["uses"] + 1,
                last_used=time.time(),
                last_duration_s=round(duration_s, 3),
            )
            data["templates"][sig] = entry
            if len(data["templates"]) > _MAX_TEMPLATES:
                oldest = sorted(data["templates"], key=lambda k: data["templates"][k].get("last_used", 0))
                for k in oldest[: len(data["templates"]) - _MAX_TEMPLATES]:
                    data["templates"].pop(k)
            self._write(data)

    def recall(self, intent: IntentSpec, fmt: str) -> PipelinePlan | None:
        entry = self._read()["templates"].get(signature(intent, fmt))
        if not entry:
            return None
        plan = PipelinePlan(**{**entry["plan"], "source": "memory"})
        return plan

    # -- named workflows ----------------------------------------------------
    def save(self, name: str, plan: PipelinePlan, description: str = "") -> None:
        key = name.strip().lower()
        if not key or len(key) > 64:
            raise ValueError("workflow name must be 1-64 characters")
        with _LOCK:
            data = self._read()
            data["saved"][key] = {
                "plan": plan.model_dump(exclude={"plan_id", "notes"}),
                "description": description[:300],
                "saved_at": time.time(),
            }
            self._write(data)

    def load(self, name: str) -> PipelinePlan | None:
        entry = self._read()["saved"].get(name.strip().lower())
        if not entry:
            return None
        return PipelinePlan(**{**entry["plan"], "source": "manual"})

    def list_saved(self) -> list[dict[str, Any]]:
        return [
            {"name": k, "description": v.get("description", ""), "steps": [n["skill"] for n in v["plan"]["nodes"]]}
            for k, v in self._read()["saved"].items()
        ]

    def delete(self, name: str) -> bool:
        with _LOCK:
            data = self._read()
            gone = data["saved"].pop(name.strip().lower(), None) is not None
            if gone:
                self._write(data)
            return gone
