import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import gc
from pathlib import Path
import time
from PIL import Image
from playwright.sync_api import Locator, Page
import torch
from browser_runner import BrowserRunner
from cloudfare_captcha_solver import handle_visible_turnstile
from contracts import AgentDecision, ChallengePayload, ExecutionResult
from ocr_captcha_solver import DdddOcrSolver, make_ocr_decision
from orchestrator import CaptchaOrchestrator
from recaptcha_v2_solver import click_recaptcha_checkbox
from recaptcha_v3_solver import solve_recaptcha_v3
from text_captcha_solver import QwenTextCaptchaSolver, make_text_captcha_decision
from visual_classifier import VisualCaptchaMethodClassifier


@dataclass
class DetectedChallenge:
    kind: str  # "text", "recaptcha_v3", "recaptcha_v2", "cloudflare", "mt_captcha", "visual_generic"
    frame_selector: str | None = None
    target_selector: str | None = None
    question: str | None = None
    input_selector: str | None = None
    notes: str = ""


def _clean_text_answer(raw_text: str | None) -> str:
    if not raw_text:
        return ""
    line = raw_text.strip().splitlines()[0].strip()
    if line.lower().startswith("answer:"):
        line = line.split(":", 1)[1].strip()
    return line.strip('"').strip("'")


def _best_visible_box(
    root: Page | Locator,
    selector: str,
    min_w: float = 20.0,
    min_h: float = 20.0,
    max_w: float | None = None,
    max_h: float | None = None,
    largest: bool = False,
) -> dict | None:
    best_box = None
    best_area = 0.0
    for el in root.locator(selector).all():
        try:
            if not el.is_visible():
                continue
            box = el.bounding_box()
            if not box:
                continue
            w, h = box["width"], box["height"]
            if w < min_w or h < min_h:
                continue
            if max_w is not None and w > max_w:
                continue
            if max_h is not None and h > max_h:
                continue
            if not largest:
                return box
            area = w * h
            if area > best_area:
                best_area = area
                best_box = box
        except Exception:
            continue
    return best_box


def _has_visible_match(page: Page, selector: str, min_w: float = 20.0, min_h: float = 20.0) -> bool:
    return _best_visible_box(page, selector, min_w=min_w, min_h=min_h) is not None


def _has_captcha_image_or_canvas(page: Page, container_loc: Locator | None) -> bool:
    img_selectors = [
        'img[src*="captcha" i]',
        'img[alt*="captcha" i]',
        'img[id*="captcha" i]',
        "canvas",
    ]
    if any(_has_visible_match(page, sel, min_w=40, min_h=20) for sel in img_selectors):
        return True
    if container_loc is not None:
        return _best_visible_box(container_loc, "img, canvas", min_w=40, min_h=20) is not None
    return False


def _find_text_captcha_container(page: Page):
    specific_selectors = [
        "#text-captcha-field",
        'input[name*="captcha" i][type="text"]',
        'input[id*="captcha" i][type="text"]',
    ]
    fallback_selectors = [
        'form input[type="text"]:not([type="hidden"])',
        'main input[type="text"]:not([type="hidden"])',
    ]
    image_phrases = ("from the image", "in the image", "on the image", "the image")

    for sel in specific_selectors + fallback_selectors:
        loc = page.locator(sel).first
        if loc.count() == 0 or not loc.is_visible():
            continue

        question = ""
        elem_id = loc.get_attribute("id")
        if elem_id:
            lbl = page.locator(f'label[for="{elem_id}"]').first
            if lbl.count() > 0:
                question = " ".join(lbl.inner_text().split())

        container_loc = page.locator('[class*="textCaptchaField"]').first
        if container_loc.count() == 0 or not container_loc.is_visible():
            container_loc = loc.locator("xpath=ancestor::*[self::form or self::div][1]").first

        if not question and container_loc is not None:
            try:
                question = " ".join(container_loc.inner_text().split())[:200]
            except Exception:
                question = ""

        # Pentru fallback-ul generic, cere să existe un text/întrebare clară și să nu fie câmp de login/căutare
        if sel in fallback_selectors:
            q_low = question.lower()
            if not question or any(w in q_low for w in ("search", "email", "username", "login", "password")):
                continue

        has_local_img = (
            _best_visible_box(container_loc, "img, canvas", min_w=50, min_h=25) is not None
            if container_loc is not None
            else False
        )
        if any(p in question.lower() for p in image_phrases) or has_local_img:
            return None, None, None

        return container_loc, question, sel

    return None, None, None


def detect_challenge_kind(page: Page) -> DetectedChallenge:
    html = page.content().lower()
    url_low = (page.url or "").lower()
    try:
        body_text = page.locator("body").inner_text().lower()
    except Exception:
        body_text = ""

    # 1. Cloudflare / Turnstile
    cf_frame_sel = 'iframe[src*="challenges.cloudflare.com"], iframe[src*="turnstile"]'
    has_cf_widget = _has_visible_match(page, cf_frame_sel, min_w=30, min_h=20) or _has_visible_match(
        page, '.cf-turnstile, [data-sitekey][class*="turnstile"]', min_w=30, min_h=20
    )
    has_cf_interstitial = any(
        k in body_text
        for k in ("checking your browser before accessing", "verify you are human", "ddos-guard")
    )
    if has_cf_widget or has_cf_interstitial:
        return DetectedChallenge(
            kind="cloudflare",
            frame_selector=cf_frame_sel if _has_visible_match(page, cf_frame_sel, min_w=20, min_h=20) else None,
            notes="Provocare Cloudflare / Turnstile",
        )

    # 2. Text CAPTCHA (înainte de euristicile v3)
    container_loc, question, input_sel = _find_text_captcha_container(page)
    if container_loc is not None:
        return DetectedChallenge(
            kind="text",
            target_selector='[class*="textCaptchaField"]',
            question=question,
            input_selector=input_sel,
            notes="Provocare text CAPTCHA cu label și câmp de răspuns",
        )

    # 3. reCAPTCHA v2
    bframe_sel = (
        'iframe[src*="recaptcha/api2/bframe"], '
        'iframe[src*="recaptcha/enterprise/bframe"], '
        'iframe[title*="recaptcha challenge" i]'
    )
    anchor_sel = 'iframe[src*="recaptcha/api2/anchor"], iframe[src*="recaptcha/enterprise/anchor"]'
    has_bframe = _has_visible_match(page, bframe_sel, min_w=50, min_h=50)
    has_anchor = _has_visible_match(page, anchor_sel, min_w=40, min_h=30)

    if has_bframe:
        return DetectedChallenge(kind="recaptcha_v2", frame_selector=bframe_sel, notes="Grilă/provocare reCAPTCHA v2 activă")
    if has_anchor:
        return DetectedChallenge(kind="recaptcha_v2", frame_selector=anchor_sel, notes="Widget / checkbox reCAPTCHA v2")

    # 4. reCAPTCHA v3
    try:
        has_grecaptcha_js = bool(
            page.evaluate(
                "() => Boolean(window.grecaptcha && (window.grecaptcha.execute || window.grecaptcha.enterprise))"
            )
        )
    except Exception:
        has_grecaptcha_js = False

    v3_markers = (
        "recaptcha-v3" in url_low
        or "recaptcha/v3" in url_low
        or has_grecaptcha_js
        or "grecaptcha.execute" in html
        or "grecaptcha.ready" in html
        or "recaptcha/api.js?render=" in html
        or "recaptcha/enterprise.js?render=" in html
    )
    if v3_markers:
        return DetectedChallenge(kind="recaptcha_v3", notes="reCAPTCHA v3 detectat")

    if _has_visible_match(page, ".g-recaptcha", min_w=40, min_h=30):
        return DetectedChallenge(kind="recaptcha_v2", notes="Container .g-recaptcha vizibil fără iframe anchor")

    # 5. MT Captcha
    mt_sel = 'iframe[src*="mtcaptcha"], .mtcaptcha, #mtcaptcha'
    if _has_visible_match(page, mt_sel, min_w=40, min_h=30):
        mt_frame = 'iframe[src*="mtcaptcha"]'
        return DetectedChallenge(
            kind="mt_captcha",
            frame_selector=mt_frame if _has_visible_match(page, mt_frame, min_w=30, min_h=20) else None,
            target_selector=mt_sel,
            notes="Widget / frame MT Captcha vizibil în DOM",
        )

    # 6. Caz vizual general
    return DetectedChallenge(kind="visual_generic", notes="Necesită clasificare vizuală / crop / grounding")


def default_verify(runner: BrowserRunner) -> bool:
    page = runner.page
    if page is None:
        return False
    try:
        txt = page.locator("body").inner_text().lower()
    except Exception:
        return False

    failure_markers = ("solved incorrectly", "incorrect", "try again", "invalid", "error", "failed")
    if any(m in txt for m in failure_markers):
        return False

    success_markers = ("solved successfully", "captcha is valid", "verification passed", "success", "human verified")
    return any(m in txt for m in success_markers)


def _find_captcha_image_box(page: Page) -> dict | None:
    selectors = [
        "form img",
        '[class*="captcha" i] img',
        '[id*="captcha" i] img',
        'img[src*="captcha" i]',
        'img[alt*="captcha" i]',
        "main img",
        "canvas",
    ]
    for sel in selectors:
        box = _best_visible_box(
            page,
            sel,
            min_w=40.0,
            min_h=20.0,
            max_w=900.0,
            max_h=700.0,
            largest=True,
        )
        if box is not None:
            return box
    return None


def _get_visual_image_path(
    page: Page,
    payload: ChallengePayload,
    fallback_path: str = "artifacts_test/visual_probe.png",
) -> Path | None:
    if payload.screenshot_path and Path(payload.screenshot_path).exists():
        return Path(payload.screenshot_path)

    out = Path(fallback_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    box = payload.element_box
    valid_payload_box = box and box.get("width", 0) > 20 and box.get("height", 0) > 20
    if not valid_payload_box:
        box = _find_captcha_image_box(page)

    if box and box.get("width", 0) > 20 and box.get("height", 0) > 20:
        page.screenshot(
            path=str(out),
            clip={
                "x": max(0.0, float(box["x"])),
                "y": max(0.0, float(box["y"])),
                "width": float(box["width"]),
                "height": float(box["height"]),
            },
        )
    else:
        page.screenshot(path=str(out), full_page=False)

    return out if out.exists() else None


def classify_visual_method(
    page: Page,
    payload: ChallengePayload,
    classifier: VisualCaptchaMethodClassifier | None,
    probe_path: str = "artifacts_test/visual_probe.png",
) -> tuple[str, float]:
    if classifier is None or classifier.model is None:
        return "normal", 0.0
    img_path = _get_visual_image_path(page, payload, fallback_path=probe_path)
    if img_path is None:
        return "normal", 0.0
    pred = classifier.predict_path(img_path)
    return pred.method, pred.confidence


def _default_solve_visual_normal(ocr_solver: DdddOcrSolver):
    def _solve_normal(page: Page, payload: ChallengePayload, img_path: Path | None) -> AgentDecision:
        if img_path is None or not img_path.exists():
            return AgentDecision(subtype="visual_normal", action="none", points=[(0.0, 0.0)], confidence=0.0)
        decision = make_ocr_decision(ocr_solver, img_path)
        print(f"[ocr] visual_normal text={getattr(decision, 'text', None)!r} (img={img_path})")
        return decision

    return _solve_normal


@contextmanager
def temporary_text_solver():
    solver = QwenTextCaptchaSolver()
    try:
        yield solver
    finally:
        del solver
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


def _decision_none(subtype: str, confidence: float = 0.0) -> AgentDecision:
    return AgentDecision(subtype=subtype, action="none", points=[(0.0, 0.0)], confidence=confidence)


def build_solver_fn(
    runner: BrowserRunner,
    visual_classifier: VisualCaptchaMethodClassifier | None = None,
    solve_visual_normal_fn=None,
    solve_visual_click_fn=None,
    solve_visual_rotate_fn=None,
):
    fallback_normal_fn = solve_visual_normal_fn or _default_solve_visual_normal(DdddOcrSolver(show_ad=False))
    visual_handlers = {
        "normal": fallback_normal_fn,
        "click": solve_visual_click_fn,
        "rotate": solve_visual_rotate_fn,
    }

    def _solve(payload: ChallengePayload, attempt: int) -> AgentDecision:
        assert runner.page is not None
        detected = detect_challenge_kind(runner.page)
        print(
            f"[attempt={attempt}] kind={detected.kind} "
            f"frame={detected.frame_selector} input={detected.input_selector} ({detected.notes})"
        )

        if detected.kind == "text" and detected.question:
            input_sel = detected.input_selector or "#text-captcha-field"
            submit_sel = 'button:has-text("Check"), button[type="submit"], input[type="submit"]'
            with temporary_text_solver() as active_solver:
                decision = make_text_captcha_decision(
                    solver=active_solver,
                    question=detected.question,
                    submit_selector=submit_sel,
                )

            cleaned = _clean_text_answer(getattr(decision, "text", None) or getattr(decision, "value", None))
            if cleaned:
                if hasattr(decision, "text"):
                    decision.text = cleaned
                if hasattr(decision, "value"):
                    decision.value = cleaned

            inp = runner.page.locator(input_sel).first
            if inp.count() > 0 and inp.is_visible():
                inp.scroll_into_view_if_needed()
                inp.click()
                inp.fill(cleaned)

            decision.action = "type"
            return decision

        if detected.kind == "cloudflare":
            handle_visible_turnstile(runner.page)
            return _decision_none("cloudflare", confidence=0.7)

        if detected.kind == "recaptcha_v2":
            res = solve_recaptcha_v3(runner.page)
            if isinstance(res, AgentDecision):
                res.action = "none"
                return res
            return _decision_none("recaptcha_v3", confidence=0.7)

        if detected.kind == "recaptcha_v3":
            res = solve_recaptcha_v3(runner.page)
            if isinstance(res, AgentDecision):
                res.action = "none"
                return res
            return _decision_none("recaptcha_v3", confidence=0.7)

        if detected.kind != "visual_generic":
            return _decision_none(detected.kind, confidence=0.2)

        img_path = _get_visual_image_path(runner.page, payload)
        if visual_classifier is None or visual_classifier.model is None or img_path is None:
            return _decision_none("visual_generic", confidence=0.0)

        pred = visual_classifier.predict_path(img_path)
        detected.kind = f"visual_{pred.method}"
        print(
            f"[attempt={attempt}] predicție vizuală -> kind={detected.kind} "
            f"(conf={pred.confidence:.3f}, img={img_path})"
        )

        handler = visual_handlers.get(pred.method)
        if callable(handler):
            return handler(runner.page, payload, img_path)

        return _decision_none(detected.kind, confidence=pred.confidence)

    return _solve


class CaptchaAgentController:
    """Controlează sesiunea Playwright și rezolvarea CAPTCHA fără a închide fereastra între apeluri."""

    def __init__(
        self,
        out_dir: str = "artifacts_test",
        headless: bool = False,
        slow_mo: int = 120,
        max_retries: int = 2,
        visual_model_path: str | Path | None = None,
        verify_fn=default_verify,
        solve_visual_normal_fn=None,
        solve_visual_click_fn=None,
        solve_visual_rotate_fn=None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.ocr_solver = DdddOcrSolver(show_ad=False)
        effective_normal_fn = solve_visual_normal_fn or _default_solve_visual_normal(self.ocr_solver)

        self.runner = BrowserRunner(
            headless=headless,
            artifacts_dir=str(self.out_dir),
            slow_mo=slow_mo,
            debug_visuals=False,
        )
        self.visual_classifier = (
            VisualCaptchaMethodClassifier(model_path=visual_model_path)
            if visual_model_path is not None
            else None
        )
        self.orchestrator = CaptchaOrchestrator(
            runner=self.runner,
            solve_fn=build_solver_fn(
                runner=self.runner,
                visual_classifier=self.visual_classifier,
                solve_visual_normal_fn=effective_normal_fn,
                solve_visual_click_fn=solve_visual_click_fn,
                solve_visual_rotate_fn=solve_visual_rotate_fn,
            ),
            verify_fn=verify_fn,
            max_retries=max_retries,
        )
        self._started = False

    def start(self) -> Page:
        if not self._started:
            self.runner.start()
            self._started = True
        assert self.runner.page is not None
        return self.runner.page

    @property
    def page(self) -> Page:
        return self.start()

    def goto(self, url: str, wait_ms: int = 1200) -> Page:
        pg = self.start()
        self.runner.goto(url)
        if wait_ms > 0:
            pg.wait_for_timeout(wait_ms)
        return pg

    def detect(self) -> DetectedChallenge:
        return detect_challenge_kind(self.page)

    def solve_current(
        self,
        challenge_id: str | None = None,
        target_selector: str | None = None,
    ) -> ExecutionResult:
        pg = self.page
        cid = challenge_id or f"challenge_{int(time.time() * 1000)}"
        return self.orchestrator.run_challenge(
            challenge_id=cid,
            url=pg.url,
            target_selector=target_selector,
        )

    def navigate_and_solve(
        self,
        url: str,
        challenge_id: str | None = None,
        target_selector: str | None = None,
        wait_ms: int = 1200,
    ) -> ExecutionResult:
        self.goto(url, wait_ms=wait_ms)
        return self.solve_current(challenge_id=challenge_id, target_selector=target_selector)

    def close(self) -> None:
        if self._started:
            try:
                self.runner.stop()
            finally:
                self._started = False

    def __enter__(self) -> "CaptchaAgentController":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def run_orchestrated_test(
    url: str,
    challenge_id: str = "test_challenge",
    out_dir: str = "artifacts_test",
    headless: bool = False,
    max_retries: int = 2,
    keep_open: bool = False,
) -> ExecutionResult:
    ctrl = CaptchaAgentController(out_dir=out_dir, headless=headless, max_retries=max_retries)
    try:
        result = ctrl.navigate_and_solve(url=url, challenge_id=challenge_id)
        print(
            f"Rezultat: status={result.status} subtype={result.subtype} "
            f"attempt={result.attempt} duration_ms={result.duration_ms} error={result.error}"
        )
        return result
    finally:
        if not keep_open:
            ctrl.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rulează detecția și rezolvarea prin CaptchaOrchestrator.")
    parser.add_argument("--url", default="https://2captcha.com/demo/normal", help="URL-ul paginii de test")
    parser.add_argument("--id", default="demo_run", help="ID-ul provocării")
    parser.add_argument("--out-dir", default="artifacts_test", help="Folderul pentru artefacte")
    parser.add_argument("--retries", type=int, default=2, help="Număr maxim de reîncercări")
    parser.add_argument("--headless", action="store_true", help="Rulează browserul fără interfață grafică")
    parser.add_argument("--keep-open", action="store_true", help="Lasă fereastra deschisă la final")
    args = parser.parse_args()

    run_orchestrated_test(
        url=args.url,
        challenge_id=args.id,
        out_dir=args.out_dir,
        headless=args.headless,
        max_retries=args.retries,
        keep_open=args.keep_open,
    )