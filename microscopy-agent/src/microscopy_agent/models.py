"""Model registry + OpenVINO helpers (Geti IR metadata aware).

Everything model-specific lives behind `resolve()` so the Geti-trained models
can replace the interim ones by dropping IR files into models.yaml, without
touching any skill contract (the "model blocker" is isolated here).
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import APP_ROOT

_REGISTRY_FILE = Path(os.environ.get("MICRO_MODELS_FILE", str(APP_ROOT / "models.yaml")))


@dataclass(frozen=True)
class ModelEntry:
    section: str
    name: str
    path: Path | None
    kind: str
    auto: bool
    extra: dict[str, Any]

    @property
    def available(self) -> bool:
        return self.path is not None and self.path.is_file()


@functools.lru_cache(maxsize=1)
def _load() -> dict[str, list[ModelEntry]]:
    raw = yaml.safe_load(_REGISTRY_FILE.read_text()) if _REGISTRY_FILE.is_file() else {}
    out: dict[str, list[ModelEntry]] = {}
    for section, entries in (raw or {}).items():
        out[section] = []
        for name, cfg in (entries or {}).items():
            env = os.environ.get(f"MICRO_MODEL_{section}_{name}".upper())
            p = env or cfg.get("path")
            path = None
            if p:
                path = Path(p) if Path(p).is_absolute() else (APP_ROOT / p).resolve()
            out[section].append(
                ModelEntry(
                    section=section,
                    name=name,
                    path=path,
                    kind=cfg.get("kind", "geti"),
                    auto=bool(cfg.get("auto", True)),
                    extra={k: v for k, v in cfg.items() if k not in ("path", "kind", "auto")},
                )
            )
    return out


def entries(section: str) -> list[ModelEntry]:
    return _load().get(section, [])


def resolve(section: str, name: str | None = None) -> ModelEntry | None:
    """Return a specific entry, or the first available auto entry."""
    for e in entries(section):
        if name is not None and e.name == name:
            return e if e.available else None
        if name is None and e.auto and e.available:
            return e
    return None


def status() -> dict[str, list[dict[str, Any]]]:
    return {
        s: [{"name": e.name, "kind": e.kind, "available": e.available, "auto": e.auto} for e in es]
        for s, es in _load().items()
    }


@functools.lru_cache(maxsize=8)
def compiled(path: str, device: str = "CPU") -> Any:
    import openvino as ov

    core = ov.Core()
    model = core.read_model(path)
    return core.compile_model(model, device), _model_info(model)


def _model_info(model: Any) -> dict[str, Any]:
    """Read Geti/getitune `model_info` rt_info (labels, mean/scale, ...)."""
    info: dict[str, Any] = {}
    try:
        rt = model.get_rt_info()
        if "model_info" in rt:
            for key in rt["model_info"]:
                try:
                    # OVAny: str() is the repr ("<OVAny class>") on recent OpenVINO; astype(str) is the value
                    info[key] = model.get_rt_info(["model_info", key]).astype(str)
                except Exception:  # noqa: BLE001 - metadata is optional
                    continue
    except Exception:  # noqa: BLE001
        return {}
    return info


def norm_from_info(info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Mean/scale for 0-255 input; defaults to ImageNet (RF-DETR)."""

    def _vec(key: str, default: list[float]) -> np.ndarray:
        v = info.get(key)
        if not v:
            return np.array(default, dtype=np.float32)
        return np.array([float(x) for x in v.replace(",", " ").split()], dtype=np.float32)

    mean = _vec("mean_values", [123.675, 116.28, 103.53])
    scale = _vec("scale_values", [58.395, 57.12, 57.375])
    return mean, scale


def labels_from_info(info: dict[str, Any]) -> list[str]:
    raw = info.get("labels", "")
    return [x for x in raw.split() if x] if raw else []
