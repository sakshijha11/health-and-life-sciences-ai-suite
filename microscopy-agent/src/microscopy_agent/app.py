# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ADK App: workflow + plugins + session service (single construction point)."""

from __future__ import annotations

from functools import lru_cache

from google.adk.apps import App
from google.adk.plugins.reflect_retry_tool_plugin import ReflectAndRetryToolPlugin
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.sessions.sqlite_session_service import SqliteSessionService

from .config import SETTINGS
from .plugins import AuditMetricsPlugin, InputGuardrailPlugin, ToolPolicyPlugin
from .registry import SkillRegistry
from .workflow import build_workflow

APP_NAME = "microscopy_agent"


@lru_cache(maxsize=1)
def registry() -> SkillRegistry:
    return SkillRegistry(SETTINGS.skills_dir)


def build_app(reg: SkillRegistry | None = None) -> App:
    reg = reg or registry()
    return App(
        name=APP_NAME,
        root_agent=build_workflow(reg),
        plugins=[
            InputGuardrailPlugin(),
            ToolPolicyPlugin(set(reg.skills)),
            AuditMetricsPlugin(),
            ReflectAndRetryToolPlugin(max_retries=2, throw_exception_if_retry_exceeded=False),
        ],
    )


def build_runner(persistent: bool = True, reg: SkillRegistry | None = None) -> Runner:
    SETTINGS.var_dir.mkdir(parents=True, exist_ok=True)
    sessions = (
        SqliteSessionService(db_path=str(SETTINGS.var_dir / "sessions.db")) if persistent else InMemorySessionService()
    )
    return Runner(app=build_app(reg), session_service=sessions)
