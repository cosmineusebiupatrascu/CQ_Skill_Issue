import time
from playwright.sync_api import Page
from contracts import AgentDecision

DEFAULT_CHECK_SELECTOR = (
    'button:has-text("Check"), '
    'input[type="submit"][value*="Check"], '
    'button[type="submit"], '
    'input[type="submit"]'
)


def _has_v3_token(page: Page) -> bool:
    token_loc = page.locator(
        'textarea[name="g-recaptcha-response"], input[name="g-recaptcha-response"]'
    ).first
    if token_loc.count() == 0:
        return False
    try:
        val = (token_loc.input_value(timeout=500) or "").strip()
        return len(val) > 0
    except Exception:
        return False


def solve_recaptcha_v3(
    page: Page,
    check_selector: str = DEFAULT_CHECK_SELECTOR,
    wait_before_check_s: float = 1.0,
    settle_timeout_s: float = 4.0,
) -> AgentDecision:
    t0 = time.perf_counter()

    # Mișcare minimă și pauză scurtă pentru scriptul v3
    deadline_token = time.monotonic() + max(0.5, wait_before_check_s)
    moved = False
    while time.monotonic() < deadline_token:
        if not moved:
            page.mouse.move(250, 250, steps=4)
            moved = True
        if _has_v3_token(page):
            break
        time.sleep(0.2)

    check_btn = page.locator(check_selector).first
    clicked_points: list[tuple[float, float]] = []
    clicked = False

    check_btn.wait_for(state="visible", timeout=5000)
    check_btn.scroll_into_view_if_needed()
    box = check_btn.bounding_box()
    if box and box["width"] > 0 and box["height"] > 0:
        cx = box["x"] + box["width"] / 2.0
        cy = box["y"] + box["height"] / 2.0
        page.mouse.move(cx, cy, steps=5)
        page.mouse.click(cx, cy)
        clicked_points.append((cx, cy))
        clicked = True

    time.sleep(min(1.0, settle_timeout_s))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[recaptcha_v3] {elapsed_ms:.1f} ms | clicked={clicked} | has_token={_has_v3_token(page)}")

    return AgentDecision(
        subtype="recaptcha_v3",
        action="click",
        points=clicked_points or [(0.0, 0.0)],
        confidence=0.8 if clicked else 0.0,
    )