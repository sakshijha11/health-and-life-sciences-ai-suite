# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download StarDist 2D_versatile_fluo (bioimage.io `fearless-crab`, BSD-3-Clause) and convert it to OpenVINO IR.

OpenVINO reads the TF SavedModel natively, so TensorFlow is not needed. Usage:
    https_proxy=... python tools/convert_stardist.py [out_dir]
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://hypha.aicell.io/bioimage-io/artifacts/fearless-crab/files/TF_SavedModel.zip"
SHA256 = "e4b609e0ef20f4b1daba5d0a508fc8993376cb0302e0b43f7ce3b6af7e9a3176"  # from the bioimage.io rdf


def main() -> int:
    import openvino as ov

    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "models" / "stardist")
    out.mkdir(parents=True, exist_ok=True)
    z = out / "TF_SavedModel.zip"
    if not z.is_file() or hashlib.sha256(z.read_bytes()).hexdigest() != SHA256:
        urllib.request.urlretrieve(URL, z)  # noqa: S310 - fixed https URL
    if hashlib.sha256(z.read_bytes()).hexdigest() != SHA256:
        print("checksum mismatch: download incomplete or model changed upstream")
        return 1
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():  # zip-slip guard
            if Path(n).is_absolute() or ".." in Path(n).parts:
                raise ValueError(f"unsafe path in archive: {n}")
        zf.extractall(out / "savedmodel")
    src = next((out / "savedmodel").rglob("saved_model.pb")).parent
    m = ov.convert_model(str(src))
    m.reshape({m.inputs[0].get_any_name(): ov.PartialShape([1, -1, -1, 1])})
    xml = out / "stardist_fluo_ov.xml"
    ov.save_model(m, str(xml), compress_to_fp16=False)
    print(f"wrote {xml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
