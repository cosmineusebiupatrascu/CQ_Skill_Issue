from dataclasses import dataclass
from playwright.sync_api import Page


@dataclass
class DetectedChallenge:
    kind: str  # "recaptcha_v3", "recaptcha_v2", "cloudflare", "mt_captcha", "visual_generic"
    frame_selector: str | None = None
    target_selector: str | None = None
    notes: str = ""


def detect_challenge_kind(page: Page) -> DetectedChallenge:
    html = page.content().lower()
    body_text = ""
    try:
        body_text = page.locator("body").inner_text().lower()
    except Exception:
        pass

    # 1. Cloudflare / Turnstile
    if (
        "challenges.cloudflare.com" in html
        or "cf-turnstile" in html
        or "checking your browser" in body_text
        or "verify you are human" in body_text
    ):
        frame_sel = 'iframe[src*="challenges.cloudflare.com"], iframe[src*="turnstile"]'
        return DetectedChallenge(
            kind="cloudflare",
            frame_selector=frame_sel if page.locator(frame_sel).count() > 0 else None,
            notes="Provocare Cloudflare / Turnstile",
        )

    # 2. MT Captcha
    if "mtcaptcha" in html or "mtcap" in html:
        return DetectedChallenge(
            kind="mt_captcha",
            notes="Semnătură MT Captcha în pagină",
        )

    # 3. reCAPTCHA v2 vs v3
    has_recaptcha_script = "google.com/recaptcha" in html or "gstatic.com/recaptcha" in html
    bframe_sel = 'iframe[src*="recaptcha/api2/bframe"], iframe[title*="recaptcha challenge" i]'
    anchor_sel = 'iframe[src*="recaptcha/api2/anchor"], iframe[title*="reCAPTCHA" i]'

    if page.locator(bframe_sel).count() > 0:
        return DetectedChallenge(
            kind="recaptcha_v2",
            frame_selector=bframe_sel,
            notes="Grilă/provocare reCAPTCHA v2 activă",
        )

    if page.locator(anchor_sel).count() > 0:
        return DetectedChallenge(
            kind="recaptcha_v2",
            frame_selector=anchor_sel,
            notes="Checkbox reCAPTCHA v2",
        )

    if has_recaptcha_script and ("v3" in html or "grecaptcha.execute" in html or page.locator("iframe").count() == 0):
        return DetectedChallenge(
            kind="recaptcha_v3",
            notes="reCAPTCHA v3 / bazat pe scor (fără widget vizibil)",
        )

    # 4. Caz vizual general (normal, text, click, rotate)
    return DetectedChallenge(
        kind="visual_generic",
        notes="Necesită clasificare vizuală / crop / grounding",
    )