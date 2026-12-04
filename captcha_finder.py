from dataclasses import dataclass
from pathlib import Path
from playwright.sync_api import Locator, Page

POSITIVE_KEYWORDS = (
    "captcha",
    "recaptcha",
    "turnstile",
    "cloudflare",
    "mtcaptcha",
    "challenge",
    "verify",
    "robot",
    "puzzle",
    "slider",
)

NEGATIVE_KEYWORDS = (
    "logo",
    "icon",
    "flag",
    "avatar",
    "banner",
    "payment",
    "social",
    "whatsapp",
    "telegram",
    "github",
    "linkedin",
    "youtube",
    "twitter",
    "facebook",
    "cookie",
    "coffee",
)


@dataclass
class CaptchaCandidate:
    tag: str
    selector_hint: str
    box: dict[str, float]
    score: float
    attrs: dict[str, str]


def _collect_attrs(loc: Locator) -> dict[str, str]:
    return loc.evaluate(
        """el => {
            const p = el.parentElement;
            return {
                tag: el.tagName.toLowerCase(),
                id: el.id || "",
                cls: (typeof el.className === "string" ? el.className : "") || "",
                src: el.getAttribute("src") || "",
                title: el.getAttribute("title") || "",
                alt: el.getAttribute("alt") || "",
                parentId: p ? (p.id || "") : "",
                parentCls: p && typeof p.className === "string" ? p.className : ""
            };
        }"""
    )


def _score_candidate(attrs: dict[str, str], box: dict[str, float], vp_w: float, vp_h: float) -> float:
    w, h = box["width"], box["height"]
    x, y = box["x"], box["y"]

    # Filtre hard: ignoră elemente prea mici, uriașe sau mult în afara viewport-ului
    if w < 24 or h < 20:
        return -100.0
    if w > vp_w * 0.9 or h > vp_h * 0.85:
        return -100.0
    if y > vp_h * 1.3 or x + w < 0 or x > vp_w:
        return -50.0

    blob = " ".join(attrs.values()).lower()
    score = 0.0

    # Semnale pozitive din atribute și părinte
    for kw in POSITIVE_KEYWORDS:
        if kw in blob:
            score += 35.0

    # Penalizare puternică pentru iconițe/logo-uri/footer
    for kw in NEGATIVE_KEYWORDS:
        if kw in blob:
            score -= 45.0

    # Bonus pe tipul de tag (canvas și iframe sunt frecvent provocări interactive)
    tag = attrs["tag"]
    if tag in {"canvas", "iframe"}:
        score += 15.0
    elif tag == "img":
        score += 8.0
    elif tag == "svg":
        score -= 5.0  # SVG-urile sunt adesea decorațiuni/iconițe dacă nu au keywords

    # Dimensiuni tipice de widget/imagine CAPTCHA (ex. 250x50, 300x78, 300x300, 400x300)
    if 100 <= w <= 550 and 40 <= h <= 500:
        score += 15.0

    # Preferă elemente aflate în zona vizibilă principală (nu în subsol)
    if 40 <= y <= vp_h * 0.85:
        score += 10.0

    return score


def find_best_captcha_target(
    page: Page,
    out_crop_path: str | None = None,
    min_score: float = 15.0,
) -> tuple[CaptchaCandidate | None, list[CaptchaCandidate]]:
    """
    Scanează elementele vizibile (img, canvas, svg, iframe), le punctează și
    opțional salvează crop-ul celui mai bun candidat.
    Returnează (best_candidate, all_ranked_candidates).
    """
    vp = page.viewport_size or {"width": 1280, "height": 800}
    vp_w, vp_h = float(vp["width"]), float(vp["height"])

    ranked: list[tuple[float, Locator, CaptchaCandidate]] = []

    for tag in ("iframe", "canvas", "img", "svg"):
        locators = page.locator(tag).all()
        for idx, loc in enumerate(locators):
            try:
                if not loc.is_visible():
                    continue
                box = loc.bounding_box()
                if not box:
                    continue

                attrs = _collect_attrs(loc)
                score = _score_candidate(attrs, box, vp_w, vp_h)
                if score < min_score:
                    continue

                hint = f"{tag}:nth-of-type({idx + 1})"
                if attrs["id"]:
                    hint = f"#{attrs['id']}"
                elif attrs["src"]:
                    hint = f'{tag}[src="{attrs["src"]}"]'

                cand = CaptchaCandidate(
                    tag=tag,
                    selector_hint=hint,
                    box=box,
                    score=score,
                    attrs=attrs,
                )
                ranked.append((score, loc, cand))
            except Exception:
                continue

    ranked.sort(key=lambda item: item[0], reverse=True)
    candidates = [item[2] for item in ranked]

    if not ranked:
        return None, []

    _, best_loc, best_cand = ranked[0]

    # Dacă e o iconiță mică (ex. 32x32 ca pe /not-a-robot) cu keyword pozitiv,
    # încearcă să capturezi containerul părinte dacă are dimensiuni rezonabile
    capture_loc = best_loc
    if best_cand.box["width"] <= 48 and best_cand.box["height"] <= 48:
        parent = best_loc.locator("xpath=..")
        p_box = parent.bounding_box()
        if p_box and 80 <= p_box["width"] <= 550 and 40 <= p_box["height"] <= 500:
            capture_loc = parent
            best_cand.box = p_box
            best_cand.selector_hint = f"{best_cand.selector_hint} >> xpath=.."

    if out_crop_path:
        Path(out_crop_path).parent.mkdir(parents=True, exist_ok=True)
        capture_loc.screenshot(path=out_crop_path)

    return best_cand, candidates