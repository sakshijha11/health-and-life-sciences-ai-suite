"""Workflow memory (ITEP-96809) and saved/manual workflows (ITEP-96806) as agent-skill folders.

Every workflow is stored in the same agentskills.io layout as the built-in skills:

    var/workflow_skills/saved/<name>/SKILL.md            frontmatter + readable steps
    var/workflow_skills/saved/<name>/references/plan.json  the validated PipelinePlan
    var/workflow_skills/learned/<signature>/...           automatic templates (same layout)

* Every accepted run stores its plan as a *learned* workflow keyed by an intent
  signature (task + format + flags); the planner reuses the best match.
* Users save a plan under a name ("save this workflow as X") and run it again
  ("run workflow X"); a hand-written folder dropped into `saved/` works the same way.
The folders load with ADK `load_skill_from_dir`, so they can be shared like any skill.
A legacy `workflow_memory.json` is migrated once on start-up.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from .config import SETTINGS
from .plan import IntentSpec, PipelinePlan

_LOCK = threading.Lock()
_MAX_TEMPLATES = 200
_SAVED, _LEARNED = "saved", "learned"


def signature(intent: IntentSpec, fmt: str) -> str:
    flags = [
        "m" if intent.wants_measurements else "",
        "mono" if intent.monolithic else "",
        "nom" if intent.skip_measurements else "",
        f"b={intent.detection_backend}" if intent.detection_backend else "",
        f"s={intent.segmentation_backend}" if intent.segmentation_backend else "",
        f"c={intent.classification_backend}" if intent.classification_backend else "",
        "d" if intent.describe_image else "",
    ]
    return "|".join([intent.task, fmt, *[f for f in flags if f]])


def slug(name: str) -> str:
    """Skill-folder name (agentskills: lowercase kebab-case, <= 64 chars). Also blocks path traversal."""
    s = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")[:64].strip("-")
    if not s:
        raise ValueError("workflow name must contain letters or digits (1-64 characters)")
    return s


def _skill_md(name: str, description: str, metadata: dict[str, Any], plan: dict[str, Any]) -> str:
    front = yaml.safe_dump({"name": name, "description": description, "metadata": metadata}, sort_keys=False,
                           allow_unicode=True).strip()
    steps = "\n".join(
        f"{i}. `{n['skill']}`" + (f" - params `{json.dumps(n['params'])}`" if n.get("params") else "")
        for i, n in enumerate(plan["nodes"], 1)
    )
    return (f"---\n{front}\n---\n\n# {metadata.get('display_name', name)}\n\n{description}\n\n## Steps\n{steps}\n\n"
            "The executable plan (typed ports, params) is in `references/plan.json`; it is validated and repaired "
            "against the current skill registry before every run.\n")


def _read_front(md: Path) -> dict[str, Any]:
    text = md.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}
    parts = text.split("---", 2)
    data = yaml.safe_load(parts[1]) if len(parts) == 3 else None
    return data if isinstance(data, dict) else {}


class WorkflowMemory:
    def __init__(self, root: Path | None = None, legacy_file: Path | None = None):
        self.root = root or SETTINGS.var_dir / "workflow_skills"
        for sub in (_SAVED, _LEARNED):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self._migrate(legacy_file or SETTINGS.memory_file)

    # -- storage --------------------------------------------------------------
    def _dir(self, kind: str, name: str) -> Path:
        return self.root / kind / slug(name)

    def _write(self, kind: str, name: str, plan: PipelinePlan | dict[str, Any], description: str,
               metadata: dict[str, Any]) -> Path:
        d = self._dir(kind, name)
        body = plan if isinstance(plan, dict) else plan.model_dump(exclude={"plan_id", "notes"})
        tmp = d.with_name(f".{d.name}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "references").mkdir(parents=True)
        (tmp / "references" / "plan.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
        (tmp / "SKILL.md").write_text(_skill_md(d.name, description, metadata, body), encoding="utf-8")
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        return d

    def _read(self, kind: str, name: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        try:
            d = self._dir(kind, name)
        except ValueError:
            return None
        md, pj = d / "SKILL.md", d / "references" / "plan.json"
        if not (md.is_file() and pj.is_file()):
            return None
        try:
            return _read_front(md), json.loads(pj.read_text(encoding="utf-8"))
        except (OSError, ValueError, yaml.YAMLError):
            return None

    def _entries(self, kind: str) -> list[tuple[Path, dict[str, Any]]]:
        out = []
        for md in sorted((self.root / kind).glob("*/SKILL.md")):
            try:
                out.append((md.parent, _read_front(md)))
            except (OSError, yaml.YAMLError):
                continue
        return out

    def _migrate(self, legacy: Path) -> None:
        if not legacy.is_file():
            return
        with _LOCK:
            try:
                data = json.loads(legacy.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
            for name, v in (data.get("saved") or {}).items():
                try:
                    if self._read(_SAVED, name) is None:
                        self._write_saved(name, v["plan"], v.get("description", ""), v.get("saved_at", time.time()))
                except (ValueError, KeyError, TypeError):
                    continue
            for sig, v in (data.get("templates") or {}).items():
                try:
                    if self._read(_LEARNED, sig) is None:
                        self._write_learned(sig, v["plan"], v.get("uses", 1), v.get("last_used", time.time()),
                                            v.get("last_duration_s", 0.0))
                except (ValueError, KeyError, TypeError):
                    continue
            legacy.replace(legacy.with_suffix(".json.migrated"))

    def _write_saved(self, name: str, plan: PipelinePlan | dict[str, Any], description: str, saved_at: float) -> None:
        steps = [n["skill"] if isinstance(n, dict) else n.skill for n in (plan["nodes"] if isinstance(plan, dict) else plan.nodes)]
        desc = (description.strip() or f"Saved microscopy workflow: {' -> '.join(steps)}.")[:300]
        desc += f" Use when the user asks to run the saved workflow '{name.strip()}'."
        self._write(_SAVED, name, plan, desc, {"kind": "saved-workflow", "display_name": name.strip()[:64],
                                               "saved_at": round(saved_at, 3)})

    def _write_learned(self, sig: str, plan: PipelinePlan | dict[str, Any], uses: int, last_used: float,
                       duration_s: float) -> None:
        desc = f"Learned workflow for requests with intent signature '{sig}' (task|format|flags); reused by the planner."
        self._write(_LEARNED, sig, plan, desc, {"kind": "learned-workflow", "signature": sig, "uses": int(uses),
                                                "last_used": round(last_used, 3), "last_duration_s": round(duration_s, 3)})

    # -- automatic templates ------------------------------------------------
    def remember(self, intent: IntentSpec, fmt: str, plan: PipelinePlan, duration_s: float) -> None:
        sig = signature(intent, fmt)
        with _LOCK:
            prev = self._read(_LEARNED, sig)
            uses = int(((prev or ({}, {}))[0].get("metadata") or {}).get("uses", 0)) + 1
            self._write_learned(sig, plan, uses, time.time(), duration_s)
            learned = self._entries(_LEARNED)
            if len(learned) > _MAX_TEMPLATES:
                learned.sort(key=lambda e: float((e[1].get("metadata") or {}).get("last_used", 0)))
                for d, _ in learned[: len(learned) - _MAX_TEMPLATES]:
                    shutil.rmtree(d, ignore_errors=True)

    def recall(self, intent: IntentSpec, fmt: str) -> PipelinePlan | None:
        sig = signature(intent, fmt)
        got = self._read(_LEARNED, sig)
        if not got or (got[0].get("metadata") or {}).get("signature") != sig:  # slug collisions never match
            return None
        return PipelinePlan(**{**got[1], "source": "memory"})

    # -- named workflows ----------------------------------------------------
    def save(self, name: str, plan: PipelinePlan, description: str = "") -> None:
        if not name.strip() or len(name.strip()) > 64:
            raise ValueError("workflow name must be 1-64 characters")
        with _LOCK:
            self._write_saved(name, plan, description, time.time())

    def load(self, name: str) -> PipelinePlan | None:
        got = self._read(_SAVED, name)
        return PipelinePlan(**{**got[1], "source": "manual"}) if got else None

    def list_saved(self) -> list[dict[str, Any]]:
        out = []
        for d, front in self._entries(_SAVED):
            got = self._read(_SAVED, d.name)
            if not got:
                continue
            meta = front.get("metadata") or {}
            out.append({"name": meta.get("display_name", d.name), "skill": d.name,
                        "description": str(front.get("description", "")),
                        "steps": [n.get("skill") for n in got[1].get("nodes", [])]})
        return out

    def skill_dir(self, name: str) -> Path | None:
        got = self._read(_SAVED, name)
        return self._dir(_SAVED, name) if got else None

    def delete(self, name: str) -> bool:
        with _LOCK:
            try:
                d = self._dir(_SAVED, name)
            except ValueError:
                return False
            if not (d / "SKILL.md").is_file():
                return False
            shutil.rmtree(d)
            return True
