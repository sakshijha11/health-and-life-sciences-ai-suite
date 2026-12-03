"""Train ResNet-18 on BloodMNIST and export an OpenVINO IR classifier (ITEP-96798 open-source
stand-in for the Geti ResNet classification model).

* Data: MedMNIST v2 BloodMNIST (Acevedo et al. 2020, peripheral blood smear single-cell crops,
  8 classes, CC BY 4.0), downloaded by the `medmnist` package (Apache-2.0) from Zenodo.
* Model: torchvision ResNet-18 (BSD-3), ImageNet init, fine-tuned on CPU.
* IR: input [N,3,S,S] RGB float 0-255 (S = --size, default 64), output logits [N,8];
  rt_info model_info carries labels / mean_values / scale_values like a Geti export, so
  `models.labels_from_info` / `norm_from_info` work unchanged.

Research/demo use only, not a diagnostic device. Usage (needs torch, torchvision, medmnist):
    https_proxy=... python tools/train_resnet_bloodmnist.py [--size 64] [--epochs 8] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

LABELS = [  # BloodMNIST class order; single tokens because model_info labels are space-separated
    "basophil", "eosinophil", "erythroblast", "immature_granulocyte",
    "lymphocyte", "monocyte", "neutrophil", "platelet",
]
MEAN = [123.675, 116.28, 103.53]
STD = [58.395, 57.12, 57.375]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64, choices=[28, 64, 128, 224])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "microscopy_poc" / "output" / "resnet_blood"))
    a = ap.parse_args()

    import medmnist
    import openvino as ov
    import torch
    import torchvision

    torch.manual_seed(0)
    np.random.seed(0)
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)

    def load(split: str) -> tuple[torch.Tensor, torch.Tensor]:
        ds = medmnist.BloodMNIST(split=split, download=True, size=a.size, root=str(out / "data"))
        x = torch.from_numpy(ds.imgs).permute(0, 3, 1, 2).float()  # N,3,S,S 0-255
        return x, torch.from_numpy(ds.labels.ravel()).long()

    xtr, ytr = load("train")
    xva, yva = load("val")
    xte, yte = load("test")
    print(f"train {len(xtr)}  val {len(xva)}  test {len(xte)}  size {a.size}")

    class Net(torch.nn.Module):
        """ResNet-18 with normalisation outside (as Geti IRs: mean/scale in model_info)."""

        def __init__(self) -> None:
            super().__init__()
            self.m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            self.m.fc = torch.nn.Linear(512, len(LABELS))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.m(x)

    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    norm = lambda x: (x - mean) / std  # noqa: E731

    def augment(x: torch.Tensor) -> torch.Tensor:
        # cells are rotation/flip invariant. At inference the crop comes from a detector box, so the
        # cell-to-crop ratio and centring vary: random zoom (0.6-1.6x) / shift (+-15%) with reflection
        # padding. Per-channel gain/offset approximates stain and white-balance differences between labs.
        n = x.shape[0]
        k = int(torch.randint(0, 4, (1,)))
        x = torch.rot90(x, k, (2, 3))
        if torch.rand(1) < 0.5:
            x = x.flip(3)
        s = torch.exp(torch.empty(n).uniform_(np.log(0.6), np.log(1.6)))
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0] = theta[:, 1, 1] = s
        theta[:, :, 2] = torch.empty(n, 2).uniform_(-0.15, 0.15)
        grid = torch.nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
        x = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        g = 1 + 0.3 * (torch.rand(n, 3, 1, 1) - 0.5)
        b = 30 * (torch.rand(n, 3, 1, 1) - 0.5)
        return (x * g + b).clamp(0, 255)

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = a.epochs * ((len(xtr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)

    def evaluate(x: torch.Tensor, y: torch.Tensor) -> tuple[float, np.ndarray]:
        net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                preds.append(net(norm(x[i : i + 512])).argmax(1))
        p = torch.cat(preds)
        cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
        np.add.at(cm, (y.numpy(), p.numpy()), 1)
        return float((p == y).float().mean()), cm

    best, best_state = -1.0, None
    for ep in range(a.epochs):
        net.train()
        t0, perm, tot = time.time(), torch.randperm(len(xtr)), 0.0
        for i in range(0, len(xtr), a.batch):
            idx = perm[i : i + a.batch]
            loss = torch.nn.functional.cross_entropy(net(norm(augment(xtr[idx]))), ytr[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        va, _ = evaluate(xva, yva)
        print(f"epoch {ep + 1}/{a.epochs}  loss {tot / len(xtr):.4f}  val acc {va:.4f}  {time.time() - t0:.0f}s")
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    te, cm = evaluate(xte, yte)
    print(f"test acc {te:.4f} (best val {best:.4f}; MedMNIST v2 paper ResNet-18 reference ~0.96)")

    net.eval()
    with torch.no_grad():
        m = ov.convert_model(net, example_input=torch.zeros(1, 3, a.size, a.size), input=[ov.PartialShape([-1, 3, a.size, a.size])])
    m.inputs[0].get_tensor().set_names({"image"})
    m.outputs[0].get_tensor().set_names({"logits"})
    info = {
        "model_type": "Classification",
        "labels": " ".join(LABELS),
        "mean_values": " ".join(map(str, MEAN)),
        "scale_values": " ".join(map(str, STD)),
        "input_size": str(a.size),
        "source": "ResNet-18 fine-tuned on MedMNIST BloodMNIST (CC BY 4.0)",
        "test_accuracy": f"{te:.4f}",
    }
    for k, v in info.items():
        m.set_rt_info(v, ["model_info", k])
    xml = out / f"resnet18_bloodmnist_{a.size}.xml"
    ov.save_model(m, str(xml))
    torch.save(net.state_dict(), out / f"resnet18_bloodmnist_{a.size}.pt")

    # parity: IR (FP16 weights) vs torch on the test split
    cm_ov = ov.Core().compile_model(str(xml), "CPU")
    xn = norm(xte).numpy()
    p_ov = np.concatenate([cm_ov(xn[i : i + 512])[0].argmax(1) for i in range(0, len(xn), 512)])
    ov_acc = float((p_ov == yte.numpy()).mean())
    print(f"IR test acc {ov_acc:.4f}")
    per_class = {LABELS[i]: round(float(cm[i, i] / max(1, cm[i].sum())), 4) for i in range(len(LABELS))}
    (out / f"resnet18_bloodmnist_{a.size}_metrics.json").write_text(
        json.dumps({"size": a.size, "epochs": a.epochs, "best_val_acc": best, "test_acc": te, "ir_test_acc": ov_acc,
                    "per_class_recall": per_class, "confusion": cm.tolist(), "labels": LABELS}, indent=2)
    )
    print(f"wrote {xml}")
    return 0 if abs(ov_acc - te) < 0.01 else 1


if __name__ == "__main__":
    raise SystemExit(main())
