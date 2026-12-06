"""
Inferensi model daun teh (v3 lokal). Dipakai oleh app.py, bisa juga lewat terminal.

Folder model (hasil ekspor notebook, mis. tea_leaf_project/deploy_v3/):
    model.pth            state_dict PyTorch
    model_config.json    model_name, class_names, non_tea_index, image_size, mean, std, threshold, ...

Pakai di Python:
    from inference import TeaLeafPredictor
    p = TeaLeafPredictor("deploy_v3")
    hasil = p.predict("daun.jpg", with_gradcam=True)
    print(hasil["status"], hasil["label"], hasil["confidence"])

Pakai di terminal:
    python inference.py daun1.jpg daun2.jpg --model-dir deploy_v3 [--threshold 0.8] [--gradcam]

Aturan keputusan (sama dengan notebook):
    argmax == non_tea      -> rejected_non_tea
    confidence < threshold -> uncertain
    selain itu             -> accepted
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def build_model(model_name: str, num_classes: int) -> nn.Module:
    """Arsitektur yang sama dengan notebook (tanpa bobot ImageNet; bobot diisi dari model.pth)."""
    if model_name == "MobileNetV2":
        m = models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif model_name == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif model_name == "ResNet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"Arsitektur tidak dikenal: {model_name}")
    return m


def _target_layer(model: nn.Module, model_name: str) -> nn.Module:
    if model_name in {"MobileNetV2", "EfficientNet-B0"}:
        return model.features[-1]
    if model_name == "ResNet50":
        return model.layer4[-1]
    raise ValueError(model_name)


def _jet(x: np.ndarray) -> np.ndarray:
    return np.stack([np.clip(1.5 - np.abs(4 * x - 3), 0, 1), np.clip(1.5 - np.abs(4 * x - 2), 0, 1),
                     np.clip(1.5 - np.abs(4 * x - 1), 0, 1)], -1)


class TeaLeafPredictor:
    def __init__(self, model_dir: str | Path, device: str | None = None, threshold: float | None = None):
        self.model_dir = Path(model_dir)
        cfg_path, w_path = self.model_dir / "model_config.json", self.model_dir / "model.pth"
        for p in (cfg_path, w_path):
            if not p.exists():
                raise FileNotFoundError(f"Tidak ditemukan: {p}")
        self.config: dict = json.loads(cfg_path.read_text(encoding="utf-8"))
        c = self.config

        self.model_name: str = c["model_name"]
        self.class_names: list[str] = list(c["class_names"])
        self.non_tea_index: int = int(c.get("non_tea_index", self.class_names.index("non_tea")))
        self.image_size: int = int(c.get("image_size", 224))
        self.threshold: float = float(threshold if threshold is not None else c.get("threshold", 0.8))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = build_model(self.model_name, len(self.class_names))
        state = torch.load(w_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:  # jaga-jaga bila checkpoint dibungkus
            state = state["state_dict"]
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(c.get("mean", [0.485, 0.456, 0.406]), c.get("std", [0.229, 0.224, 0.225])),
        ])

    # ------------------------------------------------------------ input
    @staticmethod
    def _load_image(src) -> Image.Image:
        """Terima path, bytes, file-like, atau PIL.Image; hasilnya RGB dengan orientasi EXIF benar."""
        if isinstance(src, Image.Image):
            img = src
        elif isinstance(src, (bytes, bytearray)):
            img = Image.open(io.BytesIO(src))
        elif hasattr(src, "read"):
            img = Image.open(io.BytesIO(src.read()))
        else:
            img = Image.open(src)
        return ImageOps.exif_transpose(img).convert("RGB")

    def _tensor(self, src) -> tuple[torch.Tensor, Image.Image]:
        pil = self._load_image(src).resize((self.image_size, self.image_size))
        return self.transform(pil).unsqueeze(0).to(self.device), pil

    # ---------------------------------------------------------- Grad-CAM
    def _gradcam(self, tensor: torch.Tensor, class_index: int | None = None):
        """Kembalikan (cam [H,W] float32 0..1, logits [1,C]). Memasang hook sementara pada model."""
        layer = _target_layer(self.model, self.model_name)
        acts, grads = {}, {}

        def fwd(_m, _i, out):
            acts["v"] = out
            out.register_hook(lambda g: grads.__setitem__("v", g))

        handle = layer.register_forward_hook(fwd)
        try:
            self.model.eval()
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self.model(tensor)
                idx = int(logits.argmax(dim=1).item()) if class_index is None else int(class_index)
                logits[:, idx].sum().backward()
        finally:
            handle.remove()
        w = grads["v"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * acts["v"]).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.astype(np.float32), logits.detach()

    @staticmethod
    def overlay(base: np.ndarray, cam: np.ndarray, alpha: float = 0.42) -> np.ndarray:
        heat = _jet(cam)
        out = (1 - alpha) * (base / 255.0) + alpha * heat
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # ------------------------------------------------------------ keputusan
    def decide(self, probs, threshold: float | None = None) -> dict:
        thr = self.threshold if threshold is None else float(threshold)
        probs = np.asarray(probs, dtype=float)
        order = np.argsort(-probs)
        i, j = int(order[0]), int(order[1])
        conf = float(probs[i])
        if i == self.non_tea_index:
            status = "rejected_non_tea"
        elif conf < thr:
            status = "uncertain"
        else:
            status = "accepted"
        return {"status": status, "label": self.class_names[i], "confidence": conf,
                "second_label": self.class_names[j], "margin": conf - float(probs[j])}

    # -------------------------------------------------------------- predict
    def predict(self, src, with_gradcam: bool = False, threshold: float | None = None) -> dict:
        tensor, pil = self._tensor(src)
        overlay = None
        if with_gradcam:
            cam, logits = self._gradcam(tensor)
            overlay = self.overlay(np.asarray(pil), cam)
        else:
            with torch.no_grad():
                logits = self.model(tensor)
        probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy().astype(np.float64)
        d = self.decide(probs, threshold)
        return {
            **d,
            "threshold": self.threshold if threshold is None else float(threshold),
            "probabilities": {n: float(probs[k]) for k, n in enumerate(self.class_names)},
            "gradcam_overlay": overlay,
        }


def _main() -> None:
    ap = argparse.ArgumentParser(description="Klasifikasi daun teh dengan model lokal.")
    ap.add_argument("images", nargs="+", help="path foto atau folder berisi foto")
    ap.add_argument("--model-dir", default="deploy_v3")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--gradcam", action="store_true", help="simpan overlay Grad-CAM di sebelah foto")
    a = ap.parse_args()

    files: list[Path] = []
    for s in a.images:
        p = Path(s)
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS) if p.is_dir() else [p]
    pred = TeaLeafPredictor(a.model_dir, threshold=a.threshold)
    print(f"Model {pred.model_name} | ambang {pred.threshold:.2f} | {pred.device} | {len(files)} foto\n")
    for f in files:
        r = pred.predict(f, with_gradcam=a.gradcam)
        print(f"{f.name:<40} {r['status']:<17} {r['label']:<13} {r['confidence'] * 100:5.1f}%")
        if a.gradcam and r["gradcam_overlay"] is not None:
            Image.fromarray(r["gradcam_overlay"]).save(f.with_name(f"{f.stem}_gradcam.png"))


if __name__ == "__main__":
    _main()