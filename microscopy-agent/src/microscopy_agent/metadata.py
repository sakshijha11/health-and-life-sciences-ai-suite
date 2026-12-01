# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scientific instrument metadata: OME-XML and DICOM -> one flat, PHI-free dict.

Everything returned here may reach an LLM prompt or the UI, so values are length-capped
and stripped of markup, and DICOM patient / institution tags are never copied (only
their presence is reported so the user can be warned).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from . import guardrails

# DICOM attributes that identify a person or site: never surfaced.
PHI_TAGS = (
    "PatientName", "PatientID", "PatientBirthDate", "PatientSex", "PatientAge", "OtherPatientIDs",
    "AccessionNumber", "InstitutionName", "InstitutionAddress", "ReferringPhysicianName",
    "PerformingPhysicianName", "OperatorsName", "StudyID",
)
# Radiology modalities are out of scope (guardrail category "radiology").
RADIOLOGY = {"CT", "MR", "US", "CR", "DX", "MG", "PT", "NM", "XA", "RF", "IO", "PX", "OP", "OPT", "IVUS"}
MICROSCOPY_SOP = {
    "1.2.840.10008.5.1.4.1.1.77.1.6": "VL Whole Slide Microscopy Image",
    "1.2.840.10008.5.1.4.1.1.77.1.2": "VL Microscopic Image",
    "1.2.840.10008.5.1.4.1.1.77.1.3": "VL Slide-Coordinates Microscopic Image",
    "1.2.840.10008.5.1.4.1.1.7": "Secondary Capture Image",
}


def _s(v: Any, limit: int = 64) -> str:
    return guardrails.quote_untrusted(str(v), limit).strip('"')


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


# --------------------------------------------------------------------------- OME-XML
def ome_instrument(ome_xml: str | None) -> dict[str, Any]:
    if not ome_xml:
        return {}
    try:
        root = ET.fromstring(ome_xml)
    except ET.ParseError:
        return {}

    def tag(e: ET.Element) -> str:
        return e.tag.rsplit("}", 1)[-1]

    def first(name: str) -> ET.Element | None:
        return next((e for e in root.iter() if tag(e) == name), None)

    out: dict[str, Any] = {"source": "OME-XML"}
    mic = first("Microscope")
    if mic is not None:
        out["microscope"] = _s(" ".join(filter(None, (mic.get("Manufacturer"), mic.get("Model"), mic.get("Type")))))
    obj = first("Objective")
    if obj is not None:
        out["objective"] = _clean({
            "magnification": obj.get("NominalMagnification"), "na": obj.get("LensNA"),
            "immersion": obj.get("Immersion"), "model": _s(obj.get("Model") or ""),
        })
    det = first("Detector")
    if det is not None:
        out["detector"] = _s(" ".join(filter(None, (det.get("Manufacturer"), det.get("Model"), det.get("Type")))))
    lasers = [e.get("Wavelength") for e in root.iter() if tag(e) == "Laser" and e.get("Wavelength")]
    if lasers:
        out["laser_nm"] = lasers[:16]
    chans = []
    for c in (e for e in root.iter() if tag(e) == "Channel"):
        ch = _clean({"name": _s(c.get("Name") or ""), "fluor": _s(c.get("Fluor") or ""),
                     "excitation_nm": c.get("ExcitationWavelength"), "emission_nm": c.get("EmissionWavelength")})
        if len(ch) > 1:
            chans.append(ch)
    if chans:
        out["channels"] = chans[:64]
    img = first("Image")
    acq = next((e for e in img.iter() if tag(e) == "AcquisitionDate"), None) if img is not None else None
    if acq is not None and acq.text:
        out["acquired"] = _s(acq.text, 32)
    return out if len(out) > 1 else {}


def instrument_summary(inst: dict[str, Any]) -> list[str]:
    """Human-readable lines for the inspect narrative."""
    lines = []
    if inst.get("source") == "DICOM":
        head = ", ".join(filter(None, (
            f"modality {inst['modality']}" if inst.get("modality") else "", inst.get("sop_class", ""),
            " ".join(filter(None, (inst.get("manufacturer"), inst.get("model")))),
            f"software {inst['software']}" if inst.get("software") else "",
            inst.get("photometric", ""), f"{inst['bits_stored']} bits stored" if inst.get("bits_stored") else "",
            inst.get("transfer_syntax", ""),
        )))
        lines.append(f"DICOM: {head}.")
        for p in inst.get("optical_paths", [])[:8]:
            bits = [p.get("description") or p.get("id") or "path"]
            if p.get("illumination_nm"):
                bits.append(f"{p['illumination_nm']:g} nm")
            if p.get("objective_power"):
                bits.append(f"{p['objective_power']:g}x")
            if p.get("objective_na"):
                bits.append(f"NA {p['objective_na']:g}")
            lines.append("Optical path: " + ", ".join(str(b) for b in bits) + ".")
        if inst.get("specimen"):
            lines.append(f"Specimen: {inst['specimen']}.")
        if inst.get("phi_tags_present"):
            lines.append("Warning: file is not de-identified (contains " + ", ".join(inst["phi_tags_present"])
                         + "); values were not read.")
    else:
        parts = []
        if inst.get("microscope"):
            parts.append(f"microscope {inst['microscope']}")
        obj = inst.get("objective") or {}
        if obj:
            parts.append("objective " + " ".join(filter(None, (
                f"{obj['magnification']}x" if obj.get("magnification") else "",
                f"NA {obj['na']}" if obj.get("na") else "", obj.get("immersion", ""), obj.get("model", "")))))
        if inst.get("detector"):
            parts.append(f"detector {inst['detector']}")
        if inst.get("laser_nm"):
            parts.append("lasers " + "/".join(inst["laser_nm"]) + " nm")
        if parts:
            lines.append("Instrument: " + "; ".join(parts) + ".")
        ex = [f"{c.get('name') or c.get('fluor')} ex {c.get('excitation_nm', '?')}/em {c.get('emission_nm', '?')} nm"
              for c in inst.get("channels", [])[:12] if c.get("excitation_nm") or c.get("emission_nm")]
        if ex:
            lines.append("Wavelengths: " + ", ".join(ex) + ".")
    if inst.get("acquired"):
        lines.append(f"Acquired {inst['acquired']}.")
    return lines


# --------------------------------------------------------------------------- DICOM
def _seq0(ds: Any, *path: str) -> Any:
    for name in path:
        seq = getattr(ds, name, None)
        if not seq:
            return None
        ds = seq[0]
    return ds


def dicom_pixel_spacing_um(ds: Any) -> tuple[float, float] | None:
    pm = _seq0(ds, "SharedFunctionalGroupsSequence", "PixelMeasuresSequence")
    sp = getattr(pm, "PixelSpacing", None) if pm is not None else None
    sp = sp or getattr(ds, "PixelSpacing", None) or getattr(ds, "ImagerPixelSpacing", None)
    if sp and len(sp) == 2:
        return float(sp[0]) * 1000.0, float(sp[1]) * 1000.0  # DICOM spacing is in mm
    return None


def dicom_geometry(ds: Any) -> dict[str, Any]:
    """Plane size, channels and tiling of a DICOM image (WSI files are tiled frames)."""
    rows, cols = int(ds.Rows), int(ds.Columns)
    frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    spp = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    total_r, total_c = int(getattr(ds, "TotalPixelMatrixRows", 0) or 0), int(getattr(ds, "TotalPixelMatrixColumns", 0) or 0)
    tiled = bool(total_r and total_c and (total_r > rows or total_c > cols))
    h, w = (total_r, total_c) if tiled else (rows, cols)
    per_plane = (-(-h // rows)) * (-(-w // cols)) if tiled else 1
    planes = max(1, frames // per_plane)
    paths = list(getattr(ds, "OpticalPathSequence", []) or [])
    if spp == 3:
        names = ["R", "G", "B"]
    elif planes > 1 and len(paths) == planes:
        names = [_s(getattr(p, "OpticalPathDescription", "") or getattr(p, "OpticalPathIdentifier", "") or f"Channel {i}", 48)
                 for i, p in enumerate(paths)]
    elif planes > 1:
        names = [f"Frame {i}" for i in range(planes)]
    else:
        names = ["Gray"]
    bits = int(getattr(ds, "BitsAllocated", 8) or 8)
    signed = int(getattr(ds, "PixelRepresentation", 0) or 0) == 1
    dtype = f"{'int' if signed else 'uint'}{bits if bits in (8, 16, 32) else 16}"
    return {"height": h, "width": w, "tile": (rows, cols), "tiled": tiled, "frames": frames, "planes": planes,
            "frames_per_plane": per_plane, "spp": spp, "channel_names": names, "dtype": dtype}


def dicom_instrument(ds: Any) -> dict[str, Any]:
    sop = str(getattr(ds, "SOPClassUID", ""))
    out: dict[str, Any] = {
        "source": "DICOM",
        "modality": _s(getattr(ds, "Modality", "")),
        "sop_class": MICROSCOPY_SOP.get(sop, sop),
        "manufacturer": _s(getattr(ds, "Manufacturer", "")),
        "model": _s(getattr(ds, "ManufacturerModelName", "")),
        "software": _s(getattr(ds, "SoftwareVersions", "")),
        "image_type": _s("\\".join(getattr(ds, "ImageType", []) or [])),
        "photometric": _s(getattr(ds, "PhotometricInterpretation", "")),
        "bits_stored": getattr(ds, "BitsStored", None),
        "transfer_syntax": _s(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", "") and
                              ds.file_meta.TransferSyntaxUID.name),
        "acquired": _s(getattr(ds, "AcquisitionDateTime", "") or getattr(ds, "AcquisitionDate", ""), 32),
        "specimen": _s(getattr(_seq0(ds, "SpecimenDescriptionSequence"), "SpecimenShortDescription", "") or ""),
    }
    paths = []
    for p in list(getattr(ds, "OpticalPathSequence", []) or [])[:64]:
        paths.append(_clean({
            "id": _s(getattr(p, "OpticalPathIdentifier", "")),
            "description": _s(getattr(p, "OpticalPathDescription", "")),
            "illumination_nm": getattr(p, "IlluminationWaveLength", None),
            "objective_power": getattr(p, "ObjectiveLensPower", None),
            "objective_na": getattr(p, "ObjectiveLensNumericalAperture", None),
        }))
    if paths:
        out["optical_paths"] = paths
    phi = [t for t in PHI_TAGS if str(getattr(ds, t, "") or "").strip()]
    if phi:
        out["phi_tags_present"] = phi  # names only, never the values
    return _clean(out)


def read_dicom_header(path: Path) -> Any:
    import pydicom

    try:
        return pydicom.dcmread(str(path), stop_before_pixels=True)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a rejected upload
        raise guardrails.UploadRejected(f"not a readable DICOM file ({type(exc).__name__})") from exc


def check_dicom_scope(ds: Any) -> None:
    mod = str(getattr(ds, "Modality", "") or "").upper()
    if mod in RADIOLOGY:
        raise guardrails.UploadRejected(
            f"DICOM modality {mod} is radiology; this app only analyses microscopy (SM / GM / VL microscopy images)"
        )
