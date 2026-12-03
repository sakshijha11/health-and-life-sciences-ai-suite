"""Test setup: rules mode (no LLM), isolated var dir, synthetic images."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Must happen before any microscopy_agent import (settings are read at import time).
_VAR = tempfile.mkdtemp(prefix="micro-test-")
os.environ["MICRO_VAR_DIR"] = _VAR
os.environ["MICRO_LLM_BASE_URL"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

TONSIL = Path(__file__).resolve().parents[2] / "microscopy_poc" / "sbiad800" / "Tonsil 1.ome.zarr"


def _blobs(h: int = 256, w: int = 256, n: int = 24, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    img = np.zeros((h, w), np.float32)
    for _ in range(n):
        cy, cx, r = rng.integers(16, h - 16), rng.integers(16, w - 16), rng.integers(5, 10)
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 1.0
    return img


@pytest.fixture(scope="session")
def var_dir() -> Path:
    return Path(_VAR)


@pytest.fixture(scope="session")
def png_path(tmp_path_factory) -> Path:
    from PIL import Image

    g = (_blobs() * 200 + 20).astype(np.uint8)
    p = tmp_path_factory.mktemp("img") / "cells.png"
    Image.fromarray(np.stack([g, g, g], -1)).save(p)
    return p


@pytest.fixture(scope="session")
def ometiff_path(tmp_path_factory) -> Path:
    """5-channel 16-bit OME-TIFF -> triggers the channel-mapping HITL prompt."""
    import tifffile

    chans = np.stack([(_blobs(seed=i) * 3000 + 100).astype(np.uint16) for i in range(5)])
    p = tmp_path_factory.mktemp("img") / "multi.ome.tif"
    tifffile.imwrite(
        p, chans, ome=True, metadata={"axes": "CYX", "Channel": {"Name": ["CD3", "CD20", "Ki-67", "DAPI", "CD68"]}}
    )
    return p


@pytest.fixture(scope="session")
def registry():
    from microscopy_agent.app import registry as reg

    return reg()
