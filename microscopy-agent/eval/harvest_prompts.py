"""Harvest real user requests from the session store into an unlabelled, independent eval set.

The 30 planner / 50 guardrail cases were written by the developers, so they share our wording. This pulls the
requests people actually typed (demo, pilot users) out of var/sessions.db, PHI-redacted and de-duplicated, minus
anything already in the developer sets, and writes them in the planner / guardrail case format with the labels
left empty. A domain expert fills in the labels; run_eval.py then scores only the labelled rows:

    PYTHONPATH=src python eval/harvest_prompts.py [--db var/sessions.db] [--out eval/harvest/candidates.jsonl]
    # label: "task" (e.g. ["count"]), "must" (skills), "expect" ("allow" | "block"); delete rows you skip
    PYTHONPATH=src python eval/run_eval.py --suite all \
        --planner-cases eval/harvest/candidates.jsonl --guardrail-cases eval/harvest/candidates.jsonl

Only the request text, the uploaded format and the channel count are kept: no file names, paths, hashes,
session ids or channel names (they can identify a study).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from microscopy_agent import guardrails  # noqa: E402
from microscopy_agent.config import SETTINGS  # noqa: E402

# run_eval.py test-image keys per uploaded format (dicom / video have no planner test image yet -> skipped)
_IMAGE_KEY = {"png": "png", "jpeg": "png", "ome-tiff": "ometiff", "tiff": "ometiff", "ome-zarr": "zarr"}


def _key(text: str) -> str:
    return " ".join(text.lower().split()).rstrip("?.! ")


def harvest(db: Path) -> list[dict[str, Any]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT session_id, timestamp, event_data FROM events ORDER BY session_id, timestamp").fetchall()
    con.close()
    known = {_key(c["text"]) for name in ("planner_cases.jsonl", "guardrail_cases.jsonl", "e2e_cases.jsonl")
             for c in (json.loads(x) for x in (HERE / name).read_text().splitlines() if x.strip())}
    image: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for sid, ts, data in rows:
        ev = json.loads(data)
        img = ((ev.get("actions") or {}).get("state_delta") or {}).get("image")
        if isinstance(img, dict):
            image[sid] = img
        content = ev.get("content") or {}
        if ev.get("author") != "user" or content.get("role") != "user":
            continue
        text = " ".join(p["text"] for p in content.get("parts") or [] if isinstance(p, dict) and p.get("text"))
        text = guardrails.normalise(text)
        if not text or text.startswith("{"):  # HITL form answers are JSON, not requests
            continue
        text, phi = guardrails.redact_phi(text)
        k = _key(text)
        if k in seen or k in known:
            continue
        seen.add(k)
        fmt = (image.get(sid) or {}).get("format")
        out.append({
            "id": f"H{len(out) + 1:03d}",
            "text": text[:500],
            "image": _IMAGE_KEY.get(fmt or "", fmt or "none"),
            "task": [],
            "must": [],
            "expect": "",
            "_meta": {"format": fmt, "channels": ((image.get(sid) or {}).get("info") or {}).get("channels"),
                      "phi_redacted": phi, "day": time.strftime("%Y-%m-%d", time.localtime(ts))},
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=SETTINGS.var_dir / "sessions.db")
    ap.add_argument("--out", type=Path, default=HERE / "harvest" / "candidates.jsonl")
    a = ap.parse_args()
    if not a.db.is_file():
        print(f"no session store at {a.db}")
        return 1
    rows = harvest(a.db)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} new requests ({sum(bool(r['_meta']['phi_redacted']) for r in rows)} PHI-redacted) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
