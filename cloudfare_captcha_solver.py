import time
from playwright.sync_api import Page

DEFAULT_CHECK_SELECTOR = 'button:has-text("Check"), button[type="submit"], input[type="submit"]'


def handle_visible_turnstile(page: Page, timeout_s: float = 15.0,
    check_selector: str = DEFAULT_CHECK_SELECTOR,) -> bool:
    deadline = time.monotonic() + timeout_s
    target = page.locator('iframe[src*="challenges.cloudflare.com"], .cf-turnstile, [id*="cf-chl-widget"]').first

    try:
        target.wait_for(state="visible", timeout=min(5000, int(timeout_s * 1000)))
    except Exception:
        return False

    target.scroll_into_view_if_needed()
    clicked = False

    while time.monotonic() < deadline:
        token_input = page.locator('input[name="cf-turnstile-response"]').first
        if token_input.count() > 0:
            val = (token_input.input_value() or "").strip()
            if val:
                return True

        if not clicked and time.monotonic() > (deadline - timeout_s + 1.5):
            box = target.bounding_box()
            if box and box["width"] > 0 and box["height"] > 0:
                cx = box["x"] + box["width"] / 2.0
                cy = box["y"] + box["height"] / 2.0
                page.mouse.move(cx, cy)
                page.mouse.click(cx, cy)
                clicked = True

                time.sleep(2)

                target_btn_selector = check_selector
                btn_loc = page.locator(target_btn_selector).first
                btn_loc.wait_for(state="visible", timeout=5000)
                btn_loc.scroll_into_view_if_needed()
                btn_loc.click()

        time.sleep(0.4)

    return False