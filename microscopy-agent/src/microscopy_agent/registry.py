# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skill registry: agentskills.io SKILL.md folders + typed I/O contracts.

Each skill folder holds:
    SKILL.md                    frontmatter (name == folder, description) + instructions
    references/contract.json    typed ports, params JSON schema, fallbacks, status
    scripts/<entry>.py          `run(inputs, params, ctx) -> {port: artifact}`

The same folders are loaded twice:
  * by ADK (`load_skill_from_dir` -> `SkillToolset`) so the planner LLM can
    discover skills progressively (L1 metadata, L2 instructions, L3 resources);
  * here, so the executor can call the entrypoint deterministically.
The registry also acts as the workflow memory of available skills.
"""

from __future__ import annotations

import importlib.util
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from google.adk.skills import load_skill_from_dir
from google.adk.skills import models as skill_models

from .ports import PORT_TYPES

log = logging.getLogger(__name__)

SkillFn = Callable[[dict[str, Any], dict[str, Any], "SkillContext"], dict[str, Any]]


class SkillError(RuntimeError):
    """Raised by a skill for a recoverable failure (triggers retry/fallback)."""


class SkillUnavailable(SkillError):
    """Raised when a skill's backend/model is not available on this host."""


@dataclass
class SkillContext:
    run_dir: Path
    node_id: str
    registry: "SkillRegistry"
    events: list[dict[str, Any]] = field(default_factory=list)

    def log(self, message: str, **data: Any) -> None:
        self.events.append({"node": self.node_id, "message": message, **data})


@dataclass
class PortSpec:
    types: list[str]
    required: bool = True
    description: str = ""


@dataclass
class SkillSpec:
    name: str
    description: str
    folder: Path
    adk_skill: skill_models.Skill
    category: str
    status: str
    tickets: list[str]
    inputs: dict[str, PortSpec]
    outputs: dict[str, str]
    params_schema: dict[str, Any]
    fallbacks: list[str]
    accepts_formats: list[str]
    cost: int
    entrypoint: str
    _fn: SkillFn | None = None

    @property
    def available(self) -> bool:
        return self.status == "available"

    def load_fn(self) -> SkillFn:
        if self._fn is None:
            rel, _, attr = self.entrypoint.partition(":")
            path = (self.folder / rel).resolve()
            if self.folder.resolve() not in path.parents:
                raise SkillError(f"{self.name}: entrypoint escapes skill folder")
            mod_name = f"microscopy_skill_{self.name.replace('-', '_')}"
            spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec is None or spec.loader is None:
                raise SkillError(f"{self.name}: cannot import {path}")
            module: ModuleType = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._fn = getattr(module, attr or "run")
        return self._fn

    def catalog_entry(self) -> dict[str, Any]:
        """Compact description given to the planner LLM and the UI."""
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "status": self.status,
            "inputs": {k: {"types": v.types, "required": v.required} for k, v in self.inputs.items()},
            "outputs": self.outputs,
            "params": self.params_schema.get("properties", {}),
            "accepts_formats": self.accepts_formats,
            "fallbacks": self.fallbacks,
            "tickets": self.tickets,
        }


def _load_contract(folder: Path) -> dict[str, Any]:
    path = folder / "references" / "contract.json"
    if not path.is_file():
        raise SkillError(f"{folder.name}: missing references/contract.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_contract(name: str, c: dict[str, Any]) -> None:
    for port, spec in c.get("inputs", {}).items():
        for t in spec["types"]:
            if t not in PORT_TYPES:
                raise SkillError(f"{name}: input {port} has unknown type {t}")
    for port, t in c.get("outputs", {}).items():
        if t not in PORT_TYPES:
            raise SkillError(f"{name}: output {port} has unknown type {t}")
    if c.get("params", {}).get("type", "object") != "object":
        raise SkillError(f"{name}: params schema must be an object")


class SkillRegistry:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self.skills: dict[str, SkillSpec] = {}
        self.reload()

    def reload(self) -> None:
        self.skills.clear()
        for folder in sorted(p for p in self.skills_dir.iterdir() if (p / "SKILL.md").is_file()):
            adk_skill = load_skill_from_dir(folder)  # validates the agentskills.io frontmatter
            c = _load_contract(folder)
            name = adk_skill.frontmatter.name
            _validate_contract(name, c)
            self.skills[name] = SkillSpec(
                name=name,
                description=adk_skill.frontmatter.description,
                folder=folder,
                adk_skill=adk_skill,
                category=c["category"],
                status=c.get("status", "available"),
                tickets=c.get("tickets", []),
                inputs={k: PortSpec(**v) for k, v in c.get("inputs", {}).items()},
                outputs=c.get("outputs", {}),
                params_schema=c.get("params", {"type": "object", "properties": {}}),
                fallbacks=c.get("fallbacks", []),
                accepts_formats=c.get("accepts_formats", []),
                cost=int(c.get("cost", 1)),
                entrypoint=c["entrypoint"],
            )
        log.info("Loaded %d skills: %s", len(self.skills), ", ".join(self.skills))

    def get(self, name: str) -> SkillSpec:
        if name not in self.skills:
            raise KeyError(f"unknown skill '{name}'")
        return self.skills[name]

    def available(self) -> list[SkillSpec]:
        return [s for s in self.skills.values() if s.available]

    def producers(self, port_type: str) -> list[SkillSpec]:
        """Available skills that output `port_type`, cheapest first."""
        out = [s for s in self.available() if port_type in s.outputs.values()]
        return sorted(out, key=lambda s: (s.category == "composite", s.cost, s.name))

    def adk_skills(self) -> list[skill_models.Skill]:
        return [s.adk_skill for s in self.available()]

    def catalog(self, include_planned: bool = False) -> list[dict[str, Any]]:
        return [s.catalog_entry() for s in self.skills.values() if include_planned or s.available]

    def planner_catalog(self) -> list[dict[str, Any]]:
        """Token-lean catalog for the LLM planner (available skills only)."""
        out = []
        for s in self.available():
            params = {}
            for k, v in s.params_schema.get("properties", {}).items():
                t = "|".join(map(str, v["enum"])) if "enum" in v else v.get("type", "any")
                params[k] = f"{t}" + (f"={v['default']}" if "default" in v else "")
            entry: dict[str, Any] = {
                "name": s.name,
                "does": s.description.split(". ")[0][:160],
                "in": {k: "|".join(v.types) + ("" if v.required else "?") for k, v in s.inputs.items()},
                "out": s.outputs,
            }
            if params:
                entry["params"] = params
            if s.accepts_formats:
                entry["formats"] = s.accepts_formats
            out.append(entry)
        return out
