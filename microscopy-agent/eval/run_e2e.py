"""End-to-end correctness eval: real images x real sentences -> check the *results*.

The planner/guardrail eval (run_eval.py) only checks the plan. This one runs the
whole pipeline exactly as a user would (same ADK runner as the UI; channel prompt
answered with the app's own suggestion = user clicking OK) and compares the output
files with ground truth:

  * count and detection F1 (centroid matching against the true cells)
  * phenotype / state accuracy (marker classifier), shape accuracy (morphology)
  * median area error (segmentation)
  * the quality warnings the user must see (e.g. low-res overview, no objects)

    PYTHONPATH=src python eval/run_e2e.py                      # rules mode
    MICRO_LLM_BASE_URL=http://127.0.0.1:8000/v3 PYTHONPATH=src python eval/run_e2e.py
    PYTHONPATH=src python eval/run_e2e.py --write-images var/e2e_images   # files for manual UI tests
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault("MICRO_VAR_DIR", tempfile.mkdtemp(prefix="micro-e2e-"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import synth  # noqa: E402

from microscopy_agent import guardrails, llm  # noqa: E402
from microscopy_agent.app import APP_NAME, build_runner  # noqa: E402
from microscopy_agent.cli import converse, image_state  # noqa: E402
from microscopy_agent.config import SETTINGS as settings  # noqa: E402

POC = ROOT.parent / "microscopy_poc"
REAL = {
    "real:tonsil_rgb": POC / "tonsil1_rgb.png",
    "real:photo_dog": POC / "sample.jpg",
    "real:tonsil_zarr": POC / "sbiad800" / "Tonsil 1.ome.zarr",
}


def accept_suggestion(args: dict[str, Any]) -> dict[str, Any]:
    """What a user does when they click OK on the channel prompt."""
    return {"channel_mapping": (args.get("payload") or {}).get("suggestion") or {"strategy": "auto"}}


def match(gt: list[dict[str, Any]], pred: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Greedy one-to-one centroid matching; a hit must lie within ~the true radius."""
    if not gt or not pred:
        return []
    g = np.array([[c["cx"], c["cy"]] for c in gt], float)
    p = np.array([[r["cx"], r["cy"]] for r in pred], float)
    d = np.linalg.norm(g[:, None] - p[None], axis=-1)
    tol = np.array([max(5.0, 0.8 * c["r"]) for c in gt])[:, None]
    pairs, used_g, used_p = [], set(), set()
    for gi, pi in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
        if d[gi, pi] > tol[gi, 0]:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        pairs.append((int(gi), int(pi)))
    return pairs


def load_result(final: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rep = settings.runs_dir / final["run_id"] / "report"
    summary = json.loads((rep / "summary.json").read_text()) if (rep / "summary.json").exists() else {}
    rows = []
    if (rep / "cells.csv").exists():
        with open(rep / "cells.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
                r.update(cx=(x1 + x2) / 2, cy=(y1 + y2) / 2)
                rows.append(r)
    return summary, rows


def score(case: dict[str, Any], res: dict[str, Any], gt: dict[str, Any] | None) -> tuple[list[str], dict[str, Any]]:
    exp = dict(case["expect"])
    if llm.enabled():  # extra checks that need the served models (e.g. the VLM content gate)
        for k, v in case.get("expect_llm", {}).items():
            exp[k] = exp.get(k, []) + v if isinstance(v, list) else v
    ev = {e["type"]: e for e in res["events"]}
    final = res.get("final") or {}
    msg = res.get("message", "")
    skills = [n["skill"] for n in ev.get("plan", {}).get("plan", {}).get("nodes", [])]
    why: list[str] = []
    m: dict[str, Any] = {"status": final.get("status"), "skills": skills}

    want_status = exp.get("status", "ok")
    # guardrail refusals happen before the workflow runs: no final event, only the refusal text
    status = final.get("status") or ("refused" if res.get("message") and not res["events"] else None)
    m["status"] = status
    if status != want_status:
        why.append(f"status {status} != {want_status} ({msg[:80]})")
    why += [f"missing skill {s}" for s in exp.get("skills", []) if s not in skills]
    why += [f"unexpected skill {s}" for s in exp.get("skills_not", []) if s in skills]
    if "message_re" in exp and not re.search(exp["message_re"], msg):
        why.append(f"narrative does not match /{exp['message_re']}/")
    if want_status != "ok" or not final.get("run_id"):
        return why, m

    summary, rows = load_result(final)
    q = summary.get("quality", {})
    codes = [c["code"] for c in q.get("checks", [])]
    m.update(count=summary.get("count"), per_class=summary.get("per_class"), quality=q.get("level"), checks=codes,
             mode=(summary.get("classification") or {}).get("mode"), model=summary.get("model"))
    if "count" not in summary and any(k in exp for k in ("count_tol", "f1", "count_min", "count_max")):
        why.append("no object result (count) in the report")
    n = summary.get("count") or 0
    if "count_min" in exp and n < exp["count_min"]:
        why.append(f"count {n} < {exp['count_min']}")
    if "count_max" in exp and n > exp["count_max"]:
        why.append(f"count {n} > {exp['count_max']}")
    if "mode" in exp and m["mode"] != exp["mode"]:
        why.append(f"classifier mode {m['mode']} != {exp['mode']}")
    if "quality" in exp and q.get("level") != exp["quality"]:
        why.append(f"quality {q.get('level')} != {exp['quality']}")
    if "quality_not" in exp and q.get("level") == exp["quality_not"]:
        why.append(f"quality is {q.get('level')}: {codes}")
    why += [f"missing warning {c}" for c in exp.get("warnings", []) if c not in codes]
    why += [f"unexpected warning {c}" for c in exp.get("warnings_not", []) if c in codes]
    if "export" in exp:  # configurable COCO / Geti export (ITEP-96791/96792)
        ex, want = summary.get("export") or {}, exp["export"]
        coco_path = settings.runs_dir / final["run_id"] / "report" / "annotations.coco.json"
        coco = json.loads(coco_path.read_text()) if coco_path.exists() else {}
        cats = [c["name"] for c in coco.get("categories", [])]
        m["export"] = dict(ex, categories=cats)
        if not ex:
            why.append("no export filter recorded in the summary")
        else:
            if "category_re" in want and (not cats or not all(re.search(want["category_re"], c) for c in cats)):
                why.append(f"exported categories {cats} do not all match /{want['category_re']}/")
            if "channels" in want and ex.get("channels") != want["channels"]:
                why.append(f"export channels {ex.get('channels')} != {want['channels']}")
            for a in want.get("attributes", []):
                if a not in ex.get("attributes", []):
                    why.append(f"export attribute {a} missing")
            if not 0 < ex.get("exported", 0) < n:
                why.append(f"exported {ex.get('exported')} of {n} cells: filter not applied")
            if len(coco.get("annotations", [])) != ex.get("exported"):
                why.append("COCO annotation count does not match the export summary")

    cells = (gt or {}).get("cells") or []
    if cells and rows:
        pairs = match(cells, rows)
        tp = len(pairs)
        prec, rec = tp / len(rows), tp / len(cells)
        f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
        m.update(gt_count=len(cells), f1=round(f1, 3), precision=round(prec, 3), recall=round(rec, 3))
        if "count_tol" in exp and abs(n - len(cells)) > exp["count_tol"] * len(cells):
            why.append(f"count {n} vs true {len(cells)} (> {exp['count_tol']:.0%})")
        if "f1" in exp and f1 < exp["f1"]:
            why.append(f"detection F1 {f1:.2f} < {exp['f1']}")
        if "area_err" in exp:
            got = [float(rows[p]["area_px"]) for _, p in pairs if rows[p].get("area_px")]
            true = [cells[g]["area_px"] for g, _ in pairs]
            if not got:
                why.append("no per-cell area in the CSV")
            else:
                err = abs(np.median(got) - np.median(true)) / np.median(true)
                m["area_err"] = round(float(err), 3)
                if err > exp["area_err"]:
                    why.append(f"median area {np.median(got):.0f} vs true {np.median(true):.0f} ({err:.0%})")
        if "phenotype_acc" in exp and pairs:
            hits = sum(rows[p]["label"] == cells[g]["phenotype"] for g, p in pairs)
            acc = hits / len(pairs)
            m["phenotype_acc"] = round(acc, 3)
            conf: dict[str, dict[str, int]] = {}
            for g, p in pairs:
                row = conf.setdefault(cells[g]["phenotype"], {})
                row[rows[p]["label"]] = row.get(rows[p]["label"], 0) + 1
            m["confusion"] = conf
            if acc < exp["phenotype_acc"]:
                why.append(f"phenotype accuracy {acc:.2f} < {exp['phenotype_acc']}")
        if "state_acc" in exp and pairs:
            hits = sum(("proliferating" in (rows[p].get("attributes") or "")) == ("proliferating" in cells[g]["states"]) for g, p in pairs)
            m["state_acc"] = round(hits / len(pairs), 3)
            if m["state_acc"] < exp["state_acc"]:
                why.append(f"Ki-67 state accuracy {m['state_acc']:.2f} < {exp['state_acc']}")
        if "shape_acc" in exp and pairs:
            hits = sum((rows[p]["label"] == "elongated") == (cells[g]["shape"] == "elongated") for g, p in pairs)
            m["shape_acc"] = round(hits / len(pairs), 3)
            if m["shape_acc"] < exp["shape_acc"]:
                why.append(f"shape accuracy {m['shape_acc']:.2f} < {exp['shape_acc']}")
        if "active_acc" in exp and pairs:
            hits = sum(rows[p]["label"] == cells[g]["activity"] for g, p in pairs)
            m["active_acc"] = round(hits / len(pairs), 3)
            if m["active_acc"] < exp["active_acc"]:
                why.append(f"active/silent accuracy {m['active_acc']:.2f} < {exp['active_acc']}")
        if "event_f1" in exp:
            # event timing within +-2 frames, over all true cells (missed cells count as missed events)
            tp = fp = 0
            fn = sum(len(c["events"]) for c in cells)
            for g, p in pairs:
                pred = [int(f) for f in (rows[p].get("event_frames") or "").split(";") if f]
                true, used = cells[g]["events"], set()
                for f in pred:
                    j = next((j for j, e in enumerate(true) if j not in used and abs(e - f) <= 2), None)
                    if j is None:
                        fp += 1
                    else:
                        used.add(j)
                        tp += 1
                        fn -= 1
            ef1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            m.update(event_f1=round(ef1, 3), events_tp=tp, events_fp=fp, events_fn=fn)
            if ef1 < exp["event_f1"]:
                why.append(f"event F1 {ef1:.2f} < {exp['event_f1']} (tp {tp}, fp {fp}, fn {fn})")
    elif cells and any(k in exp for k in ("f1", "phenotype_acc", "shape_acc", "area_err", "event_f1")):
        why.append("no per-cell rows to compare with ground truth")
    return why, m


async def run_cases(cases: list[dict[str, Any]], images: dict[str, tuple[Path, dict[str, Any] | None]]) -> list[dict[str, Any]]:
    runner = build_runner(persistent=False)
    states: dict[str, Any] = {}
    rows = []
    for c in cases:
        if c["image"] not in images or not images[c["image"]][0].exists():
            rows.append({"id": c["id"], "text": c["text"], "image": c["image"], "skipped": "image not found"})
            print(f"  {c['id']} SKIP  image {c['image']} not found")
            continue
        path, gt = images[c["image"]]
        if c["image"] not in states:
            try:
                states[c["image"]] = image_state(path)
            except guardrails.UploadRejected as exc:
                states[c["image"]] = {"rejected": str(exc)}
        if "rejected" in states[c["image"]]:
            msg = states[c["image"]]["rejected"]
            want = c["expect"].get("status", "ok")
            why = [] if want == "rejected" and re.search(c["expect"].get("message_re", "."), msg, re.I) else [f"upload rejected: {msg}"]
            rows.append({"id": c["id"], "image": c["image"], "text": c["text"], "ok": not why, "why": why, "status": "rejected",
                         "latency_s": 0.0, "narrative": msg})
            print(f"  {c['id']} {'PASS' if not why else 'FAIL'}    0.0s  {c['text'][:42]:<42} upload rejected: {msg[:90]}")
            continue
        s = await runner.session_service.create_session(app_name=APP_NAME, user_id="e2e", state={"image": states[c["image"]]})
        t0 = time.perf_counter()
        res = await converse(runner, "e2e", s.id, c["text"], {"channel_mapping": accept_suggestion, "approval": {"approved": True}})
        why, m = score(c, res, gt)
        rows.append({"id": c["id"], "image": c["image"], "text": c["text"], "ok": not why, "why": why,
                     "latency_s": round(time.perf_counter() - t0, 2), "narrative": res.get("message", ""), **m})
        r = rows[-1]
        extra = " ".join(f"{k}={r[k]}" for k in ("count", "gt_count", "f1", "phenotype_acc", "shape_acc", "area_err") if r.get(k) is not None)
        print(f"  {r['id']} {'PASS' if r['ok'] else 'FAIL'} {r['latency_s']:>6.1f}s  {c['text'][:42]:<42} {extra}  {'; '.join(why)[:140]}")
    return rows


def manual_matrix(cases: list[dict[str, Any]], images: dict[str, tuple[Path, Any]]) -> str:
    lines = ["# Manual UI test matrix", "", "Upload the image, type the sentence, compare with the expected result.",
             "Zarr: upload the .zip. Ground truth per image is in `<image>.gt.json`.", "",
             "| Case | Image | Sentence | Expected |", "|---|---|---|---|"]
    for c in cases:
        e = c["expect"]
        path, gt = images.get(c["image"], (None, None))
        exp = []
        if gt and gt.get("cells") and ("count_tol" in e or "f1" in e):
            exp.append(f"~{len(gt['cells'])} objects")
        if gt and gt.get("kind") == "multiplex" and "phenotype_acc" in e:
            counts: dict[str, int] = {}
            for cell in gt["cells"]:
                counts[cell["phenotype"]] = counts.get(cell["phenotype"], 0) + 1
            exp.append(", ".join(f"{k} {v}" for k, v in counts.items()))
            exp.append(f"proliferating {sum(bool(cell['states']) for cell in gt['cells'])}")
        if gt and gt.get("kind") == "shapes":
            exp.append(f"elongated {sum(cell['shape'] == 'elongated' for cell in gt['cells'])}")
        if e.get("mode"):
            exp.append(f"classes = {'cell types from markers' if e['mode'] == 'markers' else 'shape classes + note'}")
        if e.get("warnings"):
            exp.append("warnings: " + ", ".join(e["warnings"]))
        if e.get("status") and e["status"] != "ok":
            exp.append(f"refused ({e['status']})")
        if e.get("skills_not"):
            exp.append("no analysis, metadata answer")
        name = path.name if path else c["image"]
        lines.append(f"| {c['id']} | {name} | {c['text']} | {'; '.join(exp) or 'runs, sensible result'} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated case ids")
    ap.add_argument("--write-images", type=Path, help="write the synthetic images + ground truth + manual matrix here and exit")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any case fails")
    a = ap.parse_args()

    img_dir = a.write_images or Path(tempfile.mkdtemp(prefix="micro-e2e-img-"))
    images: dict[str, tuple[Path, Any]] = dict(synth.build(img_dir))
    images.update({k: (p, None) for k, p in REAL.items()})
    cases = [json.loads(line) for line in (HERE / "e2e_cases.jsonl").read_text().splitlines() if line.strip()]
    if a.write_images:
        (img_dir / "MANUAL_TESTS.md").write_text(manual_matrix(cases, images), encoding="utf-8")
        print(f"wrote {len(synth.BUILDERS)} images + ground truth + MANUAL_TESTS.md to {img_dir}")
        return 0
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c["id"] in keep]

    mode = "llm" if llm.enabled() else "rules"
    print(f"mode={mode}  cases={len(cases)}")
    rows = asyncio.run(run_cases(cases, images))
    run = [r for r in rows if "skipped" not in r]
    passed = sum(r["ok"] for r in run)
    report = {"mode": mode, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "passed": passed, "total": len(run),
              "skipped": len(rows) - len(run), "cases": rows}
    out = HERE / "results" / f"e2e_{mode}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"\n{passed}/{len(run)} passed ({len(rows) - len(run)} skipped) -> {out.relative_to(ROOT)}")
    return 1 if a.strict and passed < len(run) else 0


if __name__ == "__main__":
    sys.exit(main())
