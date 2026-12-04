from io import BytesIO
import math
from pathlib import Path
import random
import time
from typing import Callable
from PIL import Image
from playwright.sync_api import FrameLocator, Page
from contracts import AgentDecision


def _get_anchor_frame(page: Page) -> FrameLocator:
    return page.frame_locator(
        'iframe[src*="recaptcha/api2/anchor"], iframe[src*="recaptcha/enterprise/anchor"]'
    ).first


def _get_bframe(page: Page) -> FrameLocator:
    return page.frame_locator(
        'iframe[src*="recaptcha/api2/bframe"], iframe[src*="recaptcha/enterprise/bframe"]'
    ).first


def _human_mouse_move(page: Page, start_x: float, start_y: float, end_x: float, end_y: float) -> None:
    steps = random.randint(16, 26)
    ctrl_x = (start_x + end_x) / 2.0 + random.uniform(-50.0, 50.0)
    ctrl_y = (start_y + end_y) / 2.0 + random.uniform(-35.0, 35.0)

    for i in range(1, steps + 1):
        t = i / steps
        inv = 1.0 - t
        x = (inv * inv * start_x) + (2 * inv * t * ctrl_x) + (t * t * end_x)
        y = (inv * inv * start_y) + (2 * inv * t * ctrl_y) + (t * t * end_y)
        page.mouse.move(x + random.uniform(-0.7, 0.7), y + random.uniform(-0.7, 0.7))
        time.sleep(random.uniform(0.008, 0.022) * (1.0 + 0.4 * math.sin(t * math.pi)))


def _simulate_lowrisk_activity(page: Page) -> tuple[float, float]:
    vp = page.viewport_size or {"width": 1280, "height": 800}
    cur_x = random.uniform(120.0, max(160.0, vp["width"] * 0.45))
    cur_y = random.uniform(120.0, max(160.0, vp["height"] * 0.45))
    page.mouse.move(cur_x, cur_y)
    time.sleep(random.uniform(0.25, 0.55))

    next_x = random.uniform(180.0, max(220.0, vp["width"] * 0.7))
    next_y = random.uniform(150.0, max(200.0, vp["height"] * 0.6))
    _human_mouse_move(page, cur_x, cur_y, next_x, next_y)
    time.sleep(random.uniform(0.2, 0.45))

    page.mouse.wheel(0, random.randint(60, 140))
    time.sleep(random.uniform(0.25, 0.45))
    page.mouse.wheel(0, -random.randint(30, 80))
    time.sleep(random.uniform(0.2, 0.4))

    return next_x, next_y


def _is_bframe_visible(page: Page) -> bool:
    bframe_loc = page.locator(
        'iframe[src*="recaptcha/api2/bframe"], '
        'iframe[src*="recaptcha/enterprise/bframe"], '
        'iframe[title*="recaptcha challenge" i]'
    )
    for el in bframe_loc.all():
        try:
            if el.is_visible():
                box = el.bounding_box()
                if box and box["width"] > 50 and box["height"] > 50:
                    return True
        except Exception:
            continue
    return False


def click_recaptcha_checkbox(
    page: Page,
    timeout_ms: int = 8000,
    freeze_on_grid: bool = True,
    humanize: bool = True,
) -> tuple[bool, list[tuple[float, float]]]:
    anchor_iframe = page.locator(
        'iframe[src*="recaptcha/api2/anchor"], iframe[src*="recaptcha/enterprise/anchor"]'
    ).first
    anchor = _get_anchor_frame(page)
    checkbox = anchor.locator("#recaptcha-anchor").first
    checkbox.wait_for(state="visible", timeout=timeout_ms)

    clicked_points: list[tuple[float, float]] = []

    if humanize:
        cur_x, cur_y = _simulate_lowrisk_activity(page)
        anchor_iframe.scroll_into_view_if_needed()
        box = anchor_iframe.bounding_box()
        if box and box["width"] > 0 and box["height"] > 0:
            tx = box["x"] + random.uniform(24.0, 31.0)
            ty = box["y"] + (box["height"] / 2.0) + random.uniform(-3.0, 3.0)
            _human_mouse_move(page, cur_x, cur_y, tx, ty)
            time.sleep(random.uniform(0.1, 0.25))
            page.mouse.down()
            time.sleep(random.uniform(0.06, 0.12))
            page.mouse.up()
            clicked_points.append((tx, ty))
        else:
            checkbox.click()
    else:
        checkbox.click()

    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        checked = checkbox.get_attribute("aria-checked")
        if checked == "true":
            print("[recaptcha_v2] Validat direct din checkbox (low-risk).")
            return True, clicked_points

        if _is_bframe_visible(page):
            print("[recaptcha_v2] S-a deschis grila vizuală (bframe).")
            if freeze_on_grid:
                print("[FREEZE] Pagina este înghețată pe grilă pentru analiză. Folosește Resume în Playwright Inspector.")
                page.pause()
            return False, clicked_points

        time.sleep(0.25)

    return False, clicked_points


def extract_grid_challenge(page: Page, debug_dir: str | Path = "debug_recaptcha") -> tuple[str, Image.Image, int]:
    bframe = _get_bframe(page)
    header = bframe.locator(".rc-imageselect-instructions").first
    header.wait_for(state="visible", timeout=5000)
    instruction = " ".join(header.inner_text().split())

    table = bframe.locator("table.rc-imageselect-table-33, table.rc-imageselect-table-44").first
    table.wait_for(state="visible", timeout=5000)
    cls = table.get_attribute("class") or ""
    grid_size = 4 if "44" in cls else 3

    png_bytes = table.screenshot()
    grid_img = Image.open(BytesIO(png_bytes)).convert("RGB")

    out_dir = Path(debug_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_img.save(out_dir / "last_grid.png")

    return instruction, grid_img, grid_size


def split_grid_cells(grid_img: Image.Image, grid_size: int) -> list[tuple[int, int, Image.Image]]:
    w, h = grid_img.size
    cell_w = w / grid_size
    cell_h = h / grid_size
    cells: list[tuple[int, int, Image.Image]] = []

    for r in range(grid_size):
        for c in range(grid_size):
            box = (
                int(round(c * cell_w)),
                int(round(r * cell_h)),
                int(round((c + 1) * cell_w)),
                int(round((r + 1) * cell_h)),
            )
            cells.append((r, c, grid_img.crop(box)))
    return cells


def solve_recaptcha_v2(
    page: Page,
    cell_classifier: Callable[[Image.Image, str], bool],
    max_rounds: int = 4,
    freeze_on_grid: bool = True,
) -> AgentDecision:
    t0 = time.perf_counter()

    checked, clicked_points = click_recaptcha_checkbox(
        page,
        timeout_ms=8000,
        freeze_on_grid=freeze_on_grid,
        humanize=True,
    )
    if checked:
        return AgentDecision(
            subtype="recaptcha_v2",
            action="click",
            points=clicked_points or [(0.0, 0.0)],
            confidence=0.95,
        )

    if freeze_on_grid and _is_bframe_visible(page):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return AgentDecision(
            subtype="recaptcha_v2",
            action="none",
            points=clicked_points,
            confidence=0.0,
        )

    bframe = _get_bframe(page)
    anchor = _get_anchor_frame(page)

    for round_idx in range(max_rounds):
        instruction, grid_img, grid_size = extract_grid_challenge(page)
        cells = split_grid_cells(grid_img, grid_size)
        td_locators = bframe.locator("table td.rc-imageselect-tile")

        selected_indices: list[int] = []
        for idx, (r, c, cell_img) in enumerate(cells):
            if cell_classifier(cell_img, instruction):
                selected_indices.append(idx)

        print(
            f"[recaptcha_v2] runda {round_idx + 1} | {grid_size}x{grid_size} | "
            f"instr={instruction!r} | selectate={selected_indices}"
        )

        for idx in selected_indices:
            tile = td_locators.nth(idx)
            box = tile.bounding_box()
            if box:
                clicked_points.append((box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0))
            tile.click()
            time.sleep(0.4)

        verify_btn = bframe.locator("#recaptcha-verify-button").first
        verify_btn.click()
        time.sleep(1.5)

        if anchor.locator("#recaptcha-anchor").get_attribute("aria-checked") == "true":
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[recaptcha_v2] Rezolvat în {elapsed_ms:.1f} ms")
            return AgentDecision(
                subtype="recaptcha_v2",
                action="click",
                points=clicked_points or [(0.0, 0.0)],
                confidence=0.9,
            )

    return AgentDecision(
        subtype="recaptcha_v2",
        action="click",
        points=clicked_points,
        confidence=0.0,
    )