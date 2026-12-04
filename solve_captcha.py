import json
from pathlib import Path
import torch
import timm
import ollama
from PIL import Image, ImageOps
from torchvision import transforms
import ddddocr
import cv2
import numpy as np
import re

# 1. Configurare căi și modele
ROUTER_WEIGHTS = "router_easy3.pth"
CLASSES_JSON = "router_classes.json"
VLM_MODEL = "qwen2.5vl:3b"

# 2. Clasele care se rezolvă instant cu OCR în loc de VLM
OCR_CLASSES = {
    "classic character CAPTCHA",
    "distorted-word CAPTCHA",
}

# 3. Prompt-uri dedicate pentru clasele rezolvate cu VLM
CLASS_PROMPTS = {
    "rotation-block": """
Aceasta este o piesă CAPTCHA care trebuie rotită pentru a ajunge în poziția normală (verticală, dreaptă, în picioare).
Analizează orientarea obiectului/imaginii și spune în ce direcție și aproximativ cu câte grade trebuie rotită.
Răspunde STRICT în format JSON valid:
{
  "actiune": "rotire",
  "directie": "stanga | dreapta | inversata_180",
  "grade_estimate": 0
}
""",

    "other": """
Aceasta este o imagine CAPTCHA alb-negru în care trebuie să identifici obictele din coltul dreapta sus in ordinea data. in coltul din dreapta sus se afla 3 obiecte, si trebuie sa slectezi obiectele din imaginea principala in ordinea in care apar in coltul din dreapta sus. Trebuie sa dai trei pozitii, unde se afla fiecare obiect in imaginea principala (sus, jumătate, jos).
Răspunde STRICT în format JSON valid:
{
  "actiune": "selectie_elemente, 3 pozitii",
  "element_tinta": "selectarea obiectelor din coltul dreapta sus in ordinea data ,",
  "pozitie": "unde se află în obiectele (sus, jumătate, jos)"
}
""",
}

DEFAULT_PROMPT = """
Analizează această imagine CAPTCHA și explică ce acțiune trebuie făcută pentru a o rezolva.
Răspunde STRICT în format JSON valid:
{
  "actiune": "alta_actiune",
  "valoare": "rezultatul sau descrierea acțiunii"
}
"""


class ResizeWithPad:
    def __init__(self, target_size=(224, 224), fill=(255, 255, 255)):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img):
        return ImageOps.pad(
            img,
            self.target_size,
            method=Image.Resampling.BILINEAR,
            color=self.fill,
        )


class CaptchaSolverPipeline:
    def __init__(self, weights_path: str, classes_path: str, vlm_model: str = "qwen2.5vl:3b"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.vlm_model = vlm_model

        # Inițializăm motorul OCR o singură dată la pornire
        self.ocr = ddddocr.DdddOcr(show_ad=False)
       # self.ocr.set_ranges(6)

        with open(classes_path, "r", encoding="utf-8") as f:
            self.idx_to_label = {int(k): v for k, v in json.load(f).items()}

        self.router = timm.create_model(
            "mobilenetv3_small_100",
            pretrained=False,
            num_classes=len(self.idx_to_label),
        )
        self.router.load_state_dict(
            torch.load(weights_path, map_location=self.device, weights_only=True)
        )
        self.router.to(self.device).eval()

        self.transform = transforms.Compose([
            ResizeWithPad((224, 224), fill=(255, 255, 255)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def classify_type(self, image_path: Path) -> tuple[str, float]:
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.router(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            conf, pred_id = torch.max(probs, dim=0)

        return self.idx_to_label[pred_id.item()], conf.item() * 100

    def _solve_with_ocr(self, image_path: Path) -> dict:
        with open(image_path, "rb") as f:
            raw_text = self.ocr.classification(f.read())

        # Elimină orice caracter care nu este literă (a-z, A-Z) sau cifră (0-9)
        clean_text = re.sub(r"[^a-zA-Z0-9]", "", raw_text).upper()

        return {
            "actiune": "introducere_text",
            "text": clean_text,
        }

    def _solve_with_vlm(self, image_path: Path, prompt: str) -> dict:
        response = ollama.chat(
            model=self.vlm_model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [str(image_path)],
                }
            ],
            format="json",
            options={"temperature": 0.0},
        )
        return json.loads(response["message"]["content"])

    def solve(self, raw_image_path: str) -> dict:
        path = Path(raw_image_path)
        if not path.exists():
            raise FileNotFoundError(f"Imaginea nu există: {path}")

        # Pasul 1: Router-ul (Componenta 1) prezice clasa
        predicted_class, confidence = self.classify_type(path)

        # Pasul 2: Rutare către specialistul potrivit (OCR vs. VLM)
        if predicted_class in OCR_CLASSES:
            worker_folosit = "ddddocr"
            solution = self._solve_with_ocr(path)
        else:
            worker_folosit = self.vlm_model
            prompt = CLASS_PROMPTS.get(predicted_class, DEFAULT_PROMPT)
            solution = self._solve_with_vlm(path, prompt)

        return {
            "fisier": path.name,
            "clasa_detectata": predicted_class,
            "incredere_router": round(confidence, 2),
            "worker_folosit": worker_folosit,
            "rezolvare": solution,
        }


if __name__ == "__main__":
    TEST_IMAGES = [
        r"D:\FACULTATE\Code_Quest\exemple\img1.jpeg",
        r"D:\FACULTATE\Code_Quest\exemple\img2.jpeg",
        r"D:\FACULTATE\Code_Quest\exemple\img3.jpeg",
        r"D:\FACULTATE\Code_Quest\exemple\img4.jpeg",
        r"D:\FACULTATE\Code_Quest\exemple\img5.jpeg",
        r"D:\FACULTATE\Code_Quest\exemple\img6.jpeg",

    ]

    pipeline = CaptchaSolverPipeline(ROUTER_WEIGHTS, CLASSES_JSON, vlm_model=VLM_MODEL)

    for img_path in TEST_IMAGES:
        try:
            rezultat = pipeline.solve(img_path)
            print(json.dumps(rezultat, indent=2, ensure_ascii=False))
            print("-" * 60)
        except Exception as e:
            print(f"Eroare la {img_path}: {e}")