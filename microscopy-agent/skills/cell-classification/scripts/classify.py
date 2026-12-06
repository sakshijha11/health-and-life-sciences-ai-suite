"""Cell-classification skill (interim; Geti ResNet swap-in, ITEP-96798).

Interim backends, both transparent and documented in the output:
* markers    - phenotype from marker positivity on the raw stack (CD3 -> T cell, CD20 -> B cell, ...).
               Used automatically when the image has named marker channels. Multi-label attributes
               (e.g. Ki-67+ = proliferating) and a lineage hierarchy are kept per cell (ITEP-96792).
* morphology - shape classes only (small-cell / cell / elongated / cluster). These are NOT cell types.
* resnet     - open ResNet-18 trained on BloodMNIST (8 blood-cell types, tools/train_resnet_bloodmnist.py) on a
               square context crop around each cell. Blood smears only; never chosen automatically.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from microscopy_agent import gst_engine, models
from microscopy_agent.imaging import otsu_threshold, rle_decode
from microscopy_agent.ports import ClassifiedInstances, Instances, TileSet
from microscopy_agent.registry import SkillContext, SkillUnavailable

MORPH_CLASSES = {"0": "small-cell", "1": "cell", "2": "elongated", "3": "cluster"}
MORPH_DEFS = {
    "small-cell": "area < {small} px (shape class, not a cell type)",
    "cell": "round object, area {small}-{cluster} px",
    "elongated": "bounding-box aspect ratio >= 1.8 or <= 0.55",
    "cluster": "area >= {cluster} px with fill >= 0.6 (likely touching cells)",
}

# Canonical marker -> aliases (normalised: upper case, alphanumerics only).
MARKERS: dict[str, tuple[str, ...]] = {
    "CD3": ("CD3", "CD3E"), "CD4": ("CD4",), "CD8": ("CD8", "CD8A"),
    "CD20": ("CD20", "MS4A1"), "CD19": ("CD19",), "CD79A": ("CD79A",),
    "CD68": ("CD68",), "CD163": ("CD163",), "CD11C": ("CD11C",),
    "PANCK": ("PANCK", "PANCYTOKERATIN", "CYTOKERATIN", "KERATIN", "KRT", "ECAD", "ECADHERIN", "CDH1"),
    "CD31": ("CD31", "PECAM1"), "SMA": ("SMA", "ASMA", "ACTA2"),
    "KI67": ("KI67", "MKI67"), "FOXP3": ("FOXP3",), "CD45": ("CD45", "PTPRC"),
}
# (label, all markers required, lineage path). First match wins; order = specificity.
PHENOTYPES: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    ("Regulatory T cell", ("CD3", "CD4", "FOXP3"), ("immune", "lymphocyte", "T cell")),
    ("Cytotoxic T cell", ("CD3", "CD8"), ("immune", "lymphocyte", "T cell")),
    ("Helper T cell", ("CD3", "CD4"), ("immune", "lymphocyte", "T cell")),
    ("T cell", ("CD3",), ("immune", "lymphocyte")),
    ("B cell", ("CD20",), ("immune", "lymphocyte")),
    ("B cell", ("CD19",), ("immune", "lymphocyte")),
    ("B cell", ("CD79A",), ("immune", "lymphocyte")),
    ("Macrophage", ("CD68",), ("immune", "myeloid")),
    ("Macrophage", ("CD163",), ("immune", "myeloid")),
    ("Dendritic cell", ("CD11C",), ("immune", "myeloid")),
    ("Epithelial cell", ("PANCK",), ("structural",)),
    ("Endothelial cell", ("CD31",), ("structural",)),
    ("Stromal cell", ("SMA",), ("structural",)),
    ("Immune cell", ("CD45",), ("immune",)),
]
ATTRIBUTES = {"KI67": "proliferating"}  # state markers: multi-label, do not decide the lineage
NEGATIVE = "Marker-negative"
UNKNOWN = "unknown"


def resnet_predict(rgb: np.ndarray, boxes: list[list[float]], entry: models.ModelEntry) -> tuple[list[str], np.ndarray]:
    """Labels and softmax probabilities [N, C] for square context crops around each box.

    BloodMNIST images are whole single-cell crops with the surrounding smear, so the crop is a square of
    `crop_scale` x the longest box side, unmasked, resized to the IR input size.
    """
    import cv2

    cm, info = models.compiled(str(entry.path), "CPU")
    labels = models.labels_from_info(info)
    mean, scale = models.norm_from_info(info)
    side = int(cm.inputs[0].get_partial_shape()[2].get_length())
    k = float(entry.extra.get("crop_scale", 1.5))
    pad = max(side, int(k * max([max(b[2] - b[0], b[3] - b[1]) for b in boxes], default=0)))
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    crops = np.empty((len(boxes), side, side, 3), np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        half = max(4.0, k * max(x2 - x1, y2 - y1) / 2)
        x0, y0 = int(round((x1 + x2) / 2 + pad - half)), int(round((y1 + y2) / 2 + pad - half))
        n = max(2, int(round(2 * half)))
        crops[i] = cv2.resize(padded[y0 : y0 + n, x0 : x0 + n], (side, side), interpolation=cv2.INTER_AREA)
    x = ((crops - mean) / scale).transpose(0, 3, 1, 2)
    if not len(x):
        return labels, np.zeros((0, len(labels)), np.float32)
    logits = np.concatenate([cm(x[b : b + 256])[0] for b in range(0, len(x), 256)])
    e = np.exp(logits - logits.max(1, keepdims=True))
    return labels, e / e.sum(1, keepdims=True)


def resnet_predict_gst(boxes: list[list[float]], rgb: np.ndarray, entry: models.ModelEntry,
                       ctx: SkillContext | None = None) -> tuple[list[str], np.ndarray]:
    """Same crop rule, labels and softmax as `resnet_predict`; resize + inference run in a DL Streamer `gvaclassify` pipeline."""
    import openvino as ov

    try:
        logits, meta = gst_engine.classify(rgb, boxes, entry.path, float(entry.extra.get("crop_scale", 1.5)),
                                           str(entry.extra.get("device", "CPU")))
    except gst_engine.GstUnavailable as e:
        raise SkillUnavailable(str(e)) from e
    if ctx is not None:
        ctx.log("gstreamer", engine=meta["engine"], model=entry.name, traces=meta["traces"])
    labels = models.labels_from_info(models._model_info(ov.Core().read_model(str(entry.path))))
    if not len(logits):
        return labels, np.zeros((0, len(labels)), np.float32)
    e = np.exp(logits - logits.max(1, keepdims=True))
    return labels, e / e.sum(1, keepdims=True)


def _norm(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def marker_channels(names: list[str]) -> dict[str, int]:
    """Canonical marker -> channel index for channels whose name is a known marker."""
    out: dict[str, int] = {}
    for i, n in enumerate(names):
        key = _norm(n)
        for canon, aliases in MARKERS.items():
            if key in aliases and canon not in out:
                out[canon] = i
    return out


def _morph_label(area: int, fill: float, aspect: float, small: int, cluster: int) -> tuple[str, int, float]:
    aspect = aspect or 1.0
    if aspect >= 1.8 or aspect <= 0.55:
        return "elongated", 2, round(min(1.0, abs(math.log(aspect)) / math.log(1.8)), 4)
    if fill >= 0.6 and area >= cluster:
        return "cluster", 3, round(min(1.0, fill), 4)
    if area < small:
        return "small-cell", 0, round(min(1.0, 0.5 + 0.5 * (1 - area / small)), 4)
    return "cell", 1, round(min(1.0, 0.5 + 0.5 * fill), 4)


def _mapped_indices(ts: TileSet) -> list[int]:
    names = ts.stack.channel_names
    m = ts.channel_mapping
    picked: list[str] = []
    if isinstance(m.get("channels"), list):
        picked = m["channels"]
    elif isinstance(m.get("groups"), list):
        picked = [c for g in m["groups"] for c in g]
    idx = sorted({names.index(c) for c in picked if c in names})
    return idx or list(range(min(3, len(names))))


def marker_thresholds(values: dict[str, np.ndarray], min_ratio: float, overrides: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Per-marker positivity threshold from the per-cell mean intensities.

    Otsu on log intensities splits positive from negative cells. A marker whose two groups differ by
    less than `min_ratio` (median high / median low) is treated as uninformative (nobody positive).
    """
    out: dict[str, dict[str, Any]] = {}
    for m, v in values.items():
        if m in overrides:
            out[m] = {"threshold": float(overrides[m]), "informative": True, "source": "user"}
            continue
        lv = np.log1p(np.maximum(v, 0).astype(np.float64))
        if v.size < 4 or float(lv.max() - lv.min()) < 1e-6:
            out[m] = {"threshold": None, "informative": False, "source": "otsu", "ratio": 1.0}
            continue
        t = float(np.expm1(otsu_threshold(lv)))
        hi, lo = v[v > t], v[v <= t]
        ratio = float(np.median(hi) / max(float(np.median(lo)), 1e-6)) if hi.size and lo.size else 1.0
        ok = ratio >= min_ratio and hi.size >= 1
        out[m] = {"threshold": round(t, 3) if ok else None, "informative": ok, "source": "otsu",
                  "ratio": round(ratio, 2), "positive": int(hi.size) if ok else 0}
    return out


def _family(label: str) -> str:
    return "T cell" if label.endswith("T cell") else label


def _phenotype(pos: set[str], score_of: dict[str, float]) -> tuple[str, tuple[str, ...], float, bool]:
    """Most specific phenotype whose markers are all positive; conflicting lineages -> strongest, flagged."""
    hits = [(lab, req, path) for lab, req, path in PHENOTYPES if all(r in pos for r in req)]
    if not hits:
        strongest = max(score_of.values(), default=0.0)
        return NEGATIVE, ("unassigned",), round(float(np.clip(1.0 - 0.5 * strongest, 0.0, 1.0)), 4), False
    strength = {}
    for lab, req, _ in hits:
        s = min(score_of[r] for r in req)
        strength[_family(lab)] = max(strength.get(_family(lab), 0.0), s)
    ambiguous = len(strength) > 1
    best = max(strength, key=strength.get) if ambiguous else _family(hits[0][0])
    lab, req, path = next(h for h in hits if _family(h[0]) == best)
    score = min(1.0, min(score_of[r] for r in req) / 2.0)
    return lab, path, round(score, 4), ambiguous


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ts: TileSet = inputs["tiles"]
    inst: Instances = inputs["instances"]
    backend = params.get("backend", "auto")
    if backend == "geti_resnet" or (backend == "auto" and models.resolve("classifier")):
        if backend == "geti_resnet":
            raise SkillUnavailable("Geti ResNet classifier pending (models.yaml classifier.geti_resnet)")
        ctx.log("configured classifier found but adapter pending; using interim rules")
    resnet = None
    use_gst = False
    if backend == "gstreamer":  # explicit: the configured classifier model, executed by DL Streamer
        resnet = models.resolve("classifier", "geti_resnet") or models.resolve("classifier", "resnet18_bloodmnist")
        if resnet is None:
            raise SkillUnavailable("no classifier model available for the GStreamer engine")
        use_gst = True
    if backend == "resnet":
        resnet = models.resolve("classifier", "resnet18_bloodmnist")
        if resnet is None:
            raise SkillUnavailable("ResNet-18 BloodMNIST IR not found (run tools/train_resnet_bloodmnist.py; "
                                   "models.yaml classifier.resnet18_bloodmnist)")

    names = ts.stack.channel_names
    found = marker_channels(names)
    if params.get("markers"):
        wanted = {_norm(m) for m in params["markers"]}
        found = {k: v for k, v in found.items() if k in wanted or _norm(names[v]) in wanted}
    if backend == "markers" and not found:
        raise SkillUnavailable(f"no known marker channels among {names[:12]}; use backend 'morphology'")
    mode = "resnet" if resnet else "markers" if backend in ("auto", "markers") and found else "morphology"

    small = int(params.get("small_area_px", 150))
    cluster = int(params.get("cluster_area_px", 1500))
    gray = ts.rgb.max(axis=-1)
    raw = ts.stack.data
    chan_idx = sorted(set(_mapped_indices(ts)) | set(found.values()))
    feats = []
    for it in inst.items:
        mask = rle_decode(it["mask_rle"])
        ox, oy = it["mask_origin"]
        mh, mw = mask.shape
        area = int(mask.sum())
        x1, y1, x2, y2 = it["bbox_xyxy_px"]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        raw_means = {names[c]: round(float(raw[c, oy : oy + mh, ox : ox + mw][mask].mean()), 3) for c in chan_idx}
        feats.append((it, area, area / (bw * bh), bw / bh, float(gray[oy : oy + mh, ox : ox + mw][mask].mean()), raw_means))

    info: dict[str, Any] = {"mode": mode}
    engine_name = "OpenVINO"
    if mode == "markers":
        values = {m: np.array([f[5][names[i]] for f in feats], dtype=np.float64) for m, i in found.items()}
        overrides = {_norm(k): float(v) for k, v in (params.get("thresholds") or {}).items()}
        thr = marker_thresholds(values, float(params.get("min_ratio", 1.5)), overrides)
        lineage = [m for m in found if m not in ATTRIBUTES]
        present = {m for m in found if thr[m]["informative"]}
        info.update({
            "markers": {m: names[i] for m, i in found.items()},
            "thresholds": thr,
            "uninformative": sorted(set(found) - present),
        })
        labels_seen: list[str] = []
        for k, f in enumerate(feats):
            score_of = {m: float(values[m][k]) / thr[m]["threshold"] for m in present if m in lineage}
            pos = {m for m in present if values[m][k] > thr[m]["threshold"]}
            lab, path, score, amb = _phenotype({m for m in pos if m in lineage}, score_of)
            f[0]["_pheno"] = (lab, path, score, amb, sorted(pos), [ATTRIBUTES[m] for m in sorted(pos) if m in ATTRIBUTES])
            if lab not in labels_seen:
                labels_seen.append(lab)
        order = [p[0] for p in PHENOTYPES] + [NEGATIVE]
        classes = {str(i): lab for i, lab in enumerate(sorted(set(labels_seen), key=order.index))}
        defs = {}
        for lab, req, _ in PHENOTYPES:
            if lab in classes.values() and lab not in defs:
                defs[lab] = " and ".join(f"{names[found[r]]}+" for r in req)
        defs[NEGATIVE] = "no informative lineage marker above its threshold"
        info["definitions"] = {k: v for k, v in defs.items() if k in classes.values()}
        info["attributes"] = {ATTRIBUTES[m]: f"{names[found[m]]}+" for m in found if m in ATTRIBUTES}
    elif mode == "resnet":
        boxes = [f[0]["bbox_xyxy_px"] for f in feats]
        if use_gst or gst_engine.requested():  # MICRO_ENGINE=gstreamer: same model, DL Streamer executes it
            try:
                labels, probs = resnet_predict_gst(boxes, ts.rgb, resnet, ctx)
                engine_name = gst_engine.runtime().label
            except SkillUnavailable as e:
                if use_gst:
                    raise
                ctx.log("GStreamer engine unavailable; using in-process OpenVINO", reason=str(e))
                labels, probs = resnet_predict(ts.rgb, boxes, resnet)
        else:
            labels, probs = resnet_predict(ts.rgb, boxes, resnet)
        min_score = float(resnet.extra.get("min_score", 0.5))
        classes = {str(i): lab for i, lab in enumerate([*labels, UNKNOWN])}
        for f, p in zip(feats, probs):
            top = int(p.argmax())
            ok = float(p[top]) >= min_score
            f[0]["_resnet"] = (labels[top] if ok else UNKNOWN, top if ok else len(labels), round(float(p[top]), 4),
                               {labels[j]: round(float(p[j]), 4) for j in np.argsort(-p)[:3]})
        info["definitions"] = {UNKNOWN: f"top probability < {min_score} (not one of the {len(labels)} BloodMNIST "
                                        "classes, e.g. a mature red cell, or out of domain)"}
        info["note"] = ("ResNet-18 trained on MedMNIST BloodMNIST (stained peripheral blood smear single-cell crops, "
                        "CC BY 4.0). Valid for blood smears only; research use, not a diagnostic device.")
        info["min_score"] = min_score
    else:
        classes = dict(MORPH_CLASSES)
        info["definitions"] = {k: v.format(small=small, cluster=cluster) for k, v in MORPH_DEFS.items()}
        info["note"] = ("shape classes only; cell types need named marker channels (e.g. CD3, CD20) "
                        "or the Geti ResNet classifier")
    cid_of = {v: int(k) for k, v in classes.items()}

    items = []
    for it, area, fill, aspect, mean8, raw_means in feats:
        if mode == "markers":
            lab, path, score, amb, pos, attrs = it.pop("_pheno")
            extra = {"lineage": "/".join(path), "positive_markers": [names[found[m]] for m in pos],
                     "attributes": attrs, "ambiguous": amb}
            cid = cid_of[lab]
        elif mode == "resnet":
            lab, cid, score, top3 = it.pop("_resnet")
            extra = {"top3": top3}
        else:
            lab, cid, score = _morph_label(area, fill, aspect, small, cluster)
            extra = {}
        items.append({
            **it,
            "detection_class_id": it.get("class_id", 0),
            "label": lab,
            "class_id": cid,
            "score": score,
            **extra,
            "features": {
                "area_px": area,
                "fill_ratio": round(fill, 4),
                "aspect_ratio": round(aspect, 4),
                "mean_intensity_8bit": round(mean8, 2),
                "mean_intensity_raw": raw_means,
                "raw_dtype": str(raw.dtype),
            },
        })
    model = {"markers": "marker-rules (interim)", "morphology": "morphology-rules (interim)",
             "resnet": f"resnet18-bloodmnist ({engine_name})"}[mode]
    ctx.log("classified", count=len(items), mode=mode, markers=list(found))
    return {
        "classified": ClassifiedInstances(
            items=items, model=model, image_size=inst.image_size, classes=classes, info=info
        )
    }
