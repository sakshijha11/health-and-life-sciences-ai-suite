"""Download micro-sam `vit_b_lm` (SAM ViT-B fine-tuned for light microscopy, bioimage.io
`diplomatic-bug`, weights CC-BY-4.0, Archit et al. 2025 Nature Methods) and convert it to two
OpenVINO IRs for box-prompted cell segmentation (ITEP-96797 open-source stand-in for Geti SAM):

* `microsam_vitb_lm_encoder.xml`: image [1,3,1024,1024] float 0-255 (resized so the longest side
  is 1024, padded bottom/right with the pixel mean) -> embeddings [1,256,64,64].
* `microsam_vitb_lm_decoder.xml`: embeddings + boxes [N,4] xyxy in the 1024 frame ->
  low-res mask logits [N,1,256,256] + predicted IoU [N,1] (single mask per box, as micro-sam).

The conversion is checked against the reference tensors shipped with the model on Zenodo
(input.npy -> embeddings.npy, box_prompts.npy -> mask.npy). Usage (needs `segment-anything` and
torch, only for conversion; the app itself runs the IRs with OpenVINO):
    https_proxy=... python tools/convert_microsam.py [out_dir]
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np

RECORD = "https://zenodo.org/api/records/11103798/files"  # bioimage.io upload: diplomatic-bug
FILES = {
    "vit_b.pt": "f43db74bd56278513f8a349c5dca9ddf",
    "input.npy": "cd2f95d7474cd1c51f2ee7640e93c76c",
    "embeddings.npy": "ccfb00e7d4c11838de36ccd695c87e83",
    "box_prompts.npy": "d854364318d39ea638a58dbbc4311749",
    "mask.npy": "ca839e38ec594a3974c6903258bd3ced",
    "rdf.yaml": "eccc3d7972bb3235fba9bd1a0375f800",
}
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
SIDE = 1024


def _md5(p: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - integrity check against the Zenodo-published md5
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(out: Path) -> None:
    for name, md5 in FILES.items():
        p = out / name
        if not p.is_file() or _md5(p) != md5:
            urllib.request.urlretrieve(f"{RECORD}/{name}/content", p)  # noqa: S310 - fixed https URL
        if _md5(p) != md5:
            raise SystemExit(f"checksum mismatch for {name}: download incomplete or changed upstream")


def preprocess(img: np.ndarray) -> tuple[np.ndarray, float]:
    """HWC uint8 RGB -> [1,3,1024,1024] float 0-255 padded with the mean (== 0 after normalising).

    PIL bilinear, as SAM's ResizeLongestSide (cv2 resize shifts embeddings ~3% on average)."""
    from PIL import Image

    h, w = img.shape[:2]
    s = SIDE / max(h, w)
    nh, nw = int(h * s + 0.5), int(w * s + 0.5)
    r = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR), dtype=np.float32)
    x = np.empty((SIDE, SIDE, 3), np.float32)
    x[:] = MEAN
    x[:nh, :nw] = r
    return x.transpose(2, 0, 1)[None], s


def main() -> int:
    import openvino as ov
    import torch
    from segment_anything import SamPredictor, sam_model_registry

    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "microscopy_poc" / "output" / "microsam")
    out.mkdir(parents=True, exist_ok=True)
    fetch(out)
    sam = sam_model_registry["vit_b"]()
    sam.load_state_dict(torch.load(out / "vit_b.pt", map_location="cpu", weights_only=True))
    sam.eval()

    class Encoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = sam.image_encoder
            self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return self.enc((image - self.mean) / self.std)

    class Decoder(torch.nn.Module):
        """Box prompts only; the dense (no-mask) embedding is broadcast, so N is dynamic."""

        def __init__(self) -> None:
            super().__init__()
            self.pe = sam.prompt_encoder
            self.dec = sam.mask_decoder

        def forward(self, embeddings: torch.Tensor, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            coords = boxes.reshape(-1, 2, 2) + 0.5
            corners = self.pe.pe_layer.forward_with_coords(coords, (SIDE, SIDE))
            corners[:, 0, :] += self.pe.point_embeddings[2].weight
            corners[:, 1, :] += self.pe.point_embeddings[3].weight
            dense = self.pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, 64, 64)
            masks, iou = self.dec(embeddings, self.pe.get_dense_pe(), corners, dense, multimask_output=False)
            return masks, iou

    with torch.no_grad():
        enc = ov.convert_model(Encoder().eval(), example_input=torch.zeros(1, 3, SIDE, SIDE))
        dec = ov.convert_model(
            Decoder().eval(),
            example_input=(torch.zeros(1, 256, 64, 64), torch.tensor([[10.0, 10.0, 60.0, 60.0], [100.0, 90.0, 180.0, 170.0]])),
            input=[ov.PartialShape([1, 256, 64, 64]), ov.PartialShape([-1, 4])],
        )
    for m, names in ((enc, ["image"]), (dec, ["embeddings", "boxes"])):
        for port, n in zip(m.inputs, names):
            port.get_tensor().set_names({n})
    dec.outputs[0].get_tensor().set_names({"masks"})
    dec.outputs[1].get_tensor().set_names({"iou"})
    for m in (enc, dec):
        m.set_rt_info("micro-sam vit_b_lm (bioimage.io diplomatic-bug, CC-BY-4.0)", ["model_info", "source"])
        m.set_rt_info("sam_box", ["model_info", "model_type"])
    enc_xml, dec_xml = out / "microsam_vitb_lm_encoder.xml", out / "microsam_vitb_lm_decoder.xml"
    ov.save_model(enc, str(enc_xml))
    ov.save_model(dec, str(dec_xml), compress_to_fp16=False)

    # ---- check against the reference tensors published with the model, and against torch
    core = ov.Core()
    cenc, cdec = core.compile_model(str(enc_xml), "CPU"), core.compile_model(str(dec_xml), "CPU")
    img = np.load(out / "input.npy")[0].transpose(1, 2, 0)  # (520, 704, 3) uint8
    boxes = np.load(out / "box_prompts.npy")[0].astype(np.float32)  # xyxy, original pixels
    ref_mask = np.load(out / "mask.npy")[0, :, 0].astype(bool)
    x, s = preprocess(img)
    emb = cenc(x)[0]
    ref_emb = np.load(out / "embeddings.npy")
    pred = SamPredictor(sam)
    pred.set_image(img)
    torch_emb = pred.get_image_embedding().numpy()
    print(f"embeddings: max|ov-ref| {np.abs(emb - ref_emb).max():.4f}  max|ov-torch| {np.abs(emb - torch_emb).max():.4f}")
    r = cdec([emb, boxes * s])
    low, iou = r["masks"], r["iou"]
    import cv2

    h, w = img.shape[:2]
    nh, nw = int(h * s + 0.5), int(w * s + 0.5)
    ious = []
    for k in range(len(boxes)):
        up = cv2.resize(low[k, 0], (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)[:nh, :nw]
        m = cv2.resize(up, (w, h), interpolation=cv2.INTER_LINEAR) > 0
        ious.append(float((m & ref_mask[k]).sum() / max(1, (m | ref_mask[k]).sum())))
    print(f"masks vs published reference: IoU {[round(v, 3) for v in ious]}  predicted IoU {iou.ravel().round(3).tolist()}")
    ok = np.abs(emb - ref_emb).max() < 0.02 and min(ious) > 0.9
    print(f"wrote {enc_xml}\nwrote {dec_xml}\n{'OK' if ok else 'CHECK FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
