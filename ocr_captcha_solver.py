from pathlib import Path
import re
from PIL import Image
import ddddocr
from contracts import AgentDecision


def clean_ocr_text(raw_text: str | None) -> str:
    if not raw_text:
        return ""
    return re.sub(r"[^a-zA-Z0-9]", "", raw_text).upper()


class DdddOcrSolver:
    def __init__(self, show_ad: bool = False) -> None:
        self.ocr = ddddocr.DdddOcr(show_ad=show_ad)

    def solve_image(self, image: Image.Image) -> str:
        with image.convert("RGB") as rgb:
            from io import BytesIO
            buf = BytesIO()
            rgb.save(buf, format="PNG")
            raw_text = self.ocr.classification(buf.getvalue())
        return clean_ocr_text(raw_text)

    def solve_path(self, image_path: str | Path) -> str:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Imaginea OCR nu există: {path}")
        raw_text = self.ocr.classification(path.read_bytes())
        return clean_ocr_text(raw_text)


def make_ocr_decision(
    solver: DdddOcrSolver,
    image_path: str | Path,
    confidence: float = 0.85,
) -> AgentDecision:
    text = solver.solve_path(image_path)
    return AgentDecision(
        subtype="visual_normal",
        action="type" if text else "none",
        points=[(0.0, 0.0)],
        confidence=confidence if text else 0.0,
        text=text,
    )