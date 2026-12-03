"""Runtime settings, all overridable through environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    app_name: str = "microscopy_agent"
    skills_dir: Path = Path(_env("MICRO_SKILLS_DIR", str(APP_ROOT / "skills")))
    var_dir: Path = Path(_env("MICRO_VAR_DIR", str(APP_ROOT / "var")))

    # OpenVINO Model Server (OpenAI-compatible). Empty = rules-only mode.
    llm_base_url: str = _env("MICRO_LLM_BASE_URL", "")
    llm_api_key: str = _env("MICRO_LLM_API_KEY", "unused")
    planner_model: str = _env("MICRO_PLANNER_MODEL", "Qwen/Qwen3-8B")
    vlm_model: str = _env("MICRO_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
    guard_model: str = _env("MICRO_GUARD_MODEL", "Qwen/Qwen3Guard-Gen-0.6B")
    llm_timeout_s: float = float(_env("MICRO_LLM_TIMEOUT_S", "120"))
    disable_thinking: bool = _env("MICRO_LLM_DISABLE_THINKING", "1") == "1"

    # Guardrail / resource limits
    max_prompt_chars: int = int(_env("MICRO_MAX_PROMPT_CHARS", "2000"))
    max_upload_mb: int = int(_env("MICRO_MAX_UPLOAD_MB", "2048"))
    max_unzipped_mb: int = int(_env("MICRO_MAX_UNZIPPED_MB", "8192"))
    max_zip_members: int = int(_env("MICRO_MAX_ZIP_MEMBERS", "200000"))
    max_pixels: int = int(_env("MICRO_MAX_PIXELS", str(16384 * 16384)))
    max_plan_nodes: int = int(_env("MICRO_MAX_PLAN_NODES", "20"))
    max_tiles: int = int(_env("MICRO_MAX_TILES", "400"))
    planner_max_attempts: int = int(_env("MICRO_PLANNER_MAX_ATTEMPTS", "3"))
    review_max_rounds: int = int(_env("MICRO_REVIEW_MAX_ROUNDS", "2"))  # re-plans after "results not acceptable"
    domain_judge_min_conf: float = float(_env("MICRO_DOMAIN_MIN_CONF", "0.6"))

    # Platform metrics: URL of the HLS AI Suite metrics-collector (e.g. http://127.0.0.1:9000).
    # Empty = built-in unprivileged sampler (psutil + sysfs).
    metrics_url: str = _env("MICRO_METRICS_URL", "")
    metrics_interval_s: float = float(_env("MICRO_METRICS_INTERVAL_S", "1.0"))

    allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o for o in _env("MICRO_ALLOWED_ORIGINS", "http://localhost:8090,http://127.0.0.1:8090").split(",") if o
        )
    )

    @property
    def uploads_dir(self) -> Path:
        return self.var_dir / "uploads"

    @property
    def runs_dir(self) -> Path:
        return self.var_dir / "runs"

    @property
    def audit_dir(self) -> Path:
        return self.var_dir / "audit"

    @property
    def memory_file(self) -> Path:
        return self.var_dir / "workflow_memory.json"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url)


SETTINGS = Settings()
