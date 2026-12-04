from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence
from PIL import Image, ImageOps
import timm
import torch
import torch.nn as nn
from torchvision import transforms


VISUAL_METHODS = ("normal", "click", "rotate")

DEFAULT_RAW_TO_METHOD: dict[str, str] = {
    "classic character CAPTCHA": "normal",
    "rotation-block": "rotate",
    "shape_or_inverted_grayscale": "click",
    "normal": "normal",
    "click": "click",
    "rotate": "rotate",
}


@dataclass
class VisualMethodPrediction:
    method: str  # "normal" | "click" | "rotate"
    raw_label: str
    confidence: float
    probs: dict[str, float]


class ResizeWithPad:
    def __init__(self, target_size: tuple[int, int] = (224, 224), fill: tuple[int, int, int] = (255, 255, 255)):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        return ImageOps.pad(
            img,
            self.target_size,
            method=Image.Resampling.BILINEAR,
            color=self.fill,
        )


def _default_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        ResizeWithPad((img_size, img_size), fill=(255, 255, 255)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _load_class_names(classes_json_path: str | Path | None) -> tuple[str, ...]:
    default_sorted = (
        "classic character CAPTCHA",
        "rotation-block",
        "shape_or_inverted_grayscale",
    )
    if classes_json_path is None:
        return default_sorted

    p = Path(classes_json_path)
    if not p.exists():
        return default_sorted

    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        items = sorted(((int(k), str(v)) for k, v in data.items()), key=lambda x: x[0])
        return tuple(v for _, v in items)
    if isinstance(data, list):
        return tuple(str(x) for x in data)
    return default_sorted


class VisualCaptchaMethodClassifier:
    def __init__(
        self,
        model_path: str | Path | None = "router_easy3.pth",
        model_name: str = "mobilenetv3_small_100",
        class_names: Sequence[str] | None = None,
        classes_json_path: str | Path | None = "router_classes.json",
        img_size: int = 224,
        device: str | None = None,
        min_confidence: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.class_names = tuple(class_names) if class_names is not None else _load_class_names(classes_json_path)
        self.img_size = img_size
        self.min_confidence = min_confidence
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.transform = _default_transform(img_size=img_size)
        self.model: nn.Module | None = None

        if model_path is not None:
            self.load(model_path)

    def _extract_state_dict(self, ckpt: object) -> dict[str, torch.Tensor]:
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model_state_dict", "weights"):
                if isinstance(ckpt.get(key), dict):
                    return ckpt[key]
            if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                return ckpt
        raise ValueError("Format checkpoint nerecunoscut pentru state_dict.")

    def load(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint-ul nu există: {path}")

        ckpt = torch.load(str(path), map_location=self.device)
        if isinstance(ckpt, nn.Module):
            model = ckpt
        else:
            state_dict = self._extract_state_dict(ckpt)
            cleaned = {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in state_dict.items()
            }
            num_classes = len(self.class_names)
            model = timm.create_model(self.model_name, pretrained=False, num_classes=num_classes)
            model.load_state_dict(cleaned, strict=True)

        model.to(self.device)
        model.eval()
        self.model = model

    def _map_to_method(self, raw_label: str) -> str:
        mapped = DEFAULT_RAW_TO_METHOD.get(raw_label)
        if mapped in VISUAL_METHODS:
            return mapped
        low = raw_label.lower()
        if "rotat" in low:
            return "rotate"
        if "click" in low or "shape" in low or "inverted" in low:
            return "click"
        return "normal"

    @torch.inference_mode()
    def predict_image(self, image: Image.Image) -> VisualMethodPrediction:
        if self.model is None:
            raise RuntimeError("Modelul vizual nu este încărcat.")

        rgb = image.convert("RGB")
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        probs_t = torch.softmax(logits.float().squeeze(0), dim=-1)
        probs_list = [float(x) for x in probs_t.cpu().tolist()]

        best_idx = int(torch.argmax(probs_t).item())
        best_conf = probs_list[best_idx] if best_idx < len(probs_list) else 0.0
        raw_label = (
            self.class_names[best_idx]
            if best_idx < len(self.class_names)
            else "classic character CAPTCHA"
        )
        method = self._map_to_method(raw_label)
        if best_conf < self.min_confidence:
            method = "normal"

        probs_map = {
            (self.class_names[i] if i < len(self.class_names) else f"class_{i}"): p
            for i, p in enumerate(probs_list)
        }
        return VisualMethodPrediction(
            method=method,
            raw_label=raw_label,
            confidence=best_conf,
            probs=probs_map,
        )

    def predict_path(self, image_path: str | Path) -> VisualMethodPrediction:
        with Image.open(image_path) as im:
            return self.predict_image(im.copy())