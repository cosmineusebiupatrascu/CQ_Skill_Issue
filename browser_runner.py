import time
from pathlib import Path
from playwright.sync_api import Frame, FrameLocator, Locator, Page, sync_playwright


class BrowserRunner:
    def __init__(
        self,
        headless: bool = False,
        artifacts_dir: str = "artifacts",
        slow_mo: int = 250,
        debug_visuals: bool = True,
    ) -> None:
        self.headless = headless
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.slow_mo = slow_mo
        self.debug_visuals = debug_visuals

        self._playwright = None
        self._browser = None
        self._context = None
        self.page: Page | None = None

    def start(self) -> None:
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=self.headless,
            slow_mo=self.slow_mo,
        )
        self._context = self._browser.new_context(viewport={"width": 1280, "height": 800})
        self.page = self._context.new_page()

    def stop(self) -> None:
        if self._context:
            self._context.close()
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()

    def goto(self, url: str, timeout_ms: int = 15000) -> None:
        assert self.page is not None
        self.page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)

    def _scope(self, frame_selector: str | None = None) -> Page | FrameLocator:
        assert self.page is not None
        if frame_selector:
            return self.page.frame_locator(frame_selector)
        return self.page

    def capture_target(
        self,
        challenge_id: str,
        selector: str | None = None,
        frame_selector: str | None = None,
    ) -> tuple[str, dict[str, float] | None]:
        assert self.page is not None
        out_path = self.artifacts_dir / f"{challenge_id}_shot.png"
        scope = self._scope(frame_selector)

        if selector:
            locator: Locator = scope.locator(selector).first
            locator.wait_for(state="visible", timeout=5000)
            box = locator.bounding_box()
            if box and frame_selector:
                frame_box = self.page.locator(frame_selector).first.bounding_box()
                if frame_box:
                    box = {
                        "x": frame_box["x"] + box["x"],
                        "y": frame_box["y"] + box["y"],
                        "width": box["width"],
                        "height": box["height"],
                    }
            locator.screenshot(path=str(out_path))
            return str(out_path), box

        if frame_selector:
            frame_box = self.page.locator(frame_selector).first.bounding_box()
            self.page.locator(frame_selector).first.screenshot(path=str(out_path))
            return str(out_path), frame_box

        self.page.screenshot(path=str(out_path), full_page=False)
        return str(out_path), None

    def _to_page_coords(
        self,
        x_rel: float,
        y_rel: float,
        img_width: float,
        img_height: float,
        target_box: dict[str, float] | None,
    ) -> tuple[float, float]:
        if not target_box:
            return x_rel, y_rel

        scale_x = target_box["width"] / max(img_width, 1.0)
        scale_y = target_box["height"] / max(img_height, 1.0)
        return target_box["x"] + x_rel * scale_x, target_box["y"] + y_rel * scale_y

    def _mark_point(self, x: float, y: float, label: str = "") -> None:
        if not self.debug_visuals or not self.page:
            return
        try:
            self.page.evaluate(
                """([x, y, label]) => {
                    const dot = document.createElement('div');
                    dot.style.cssText = `
                        position: fixed;
                        left: ${x - 7}px;
                        top: ${y - 7}px;
                        width: 14px;
                        height: 14px;
                        border-radius: 50%;
                        background: #e11d48;
                        border: 2px solid #ffffff;
                        box-shadow: 0 0 8px rgba(0, 0, 0, 0.75);
                        z-index: 2147483647;
                        pointer-events: none;
                    `;
                    document.body.appendChild(dot);

                    if (label) {
                        const tag = document.createElement('div');
                        tag.textContent = label;
                        tag.style.cssText = `
                            position: fixed;
                            left: ${x + 10}px;
                            top: ${y - 10}px;
                            padding: 2px 6px;
                            background: #111827;
                            color: #ffffff;
                            font: 11px sans-serif;
                            border-radius: 4px;
                            z-index: 2147483647;
                            pointer-events: none;
                        `;
                        document.body.appendChild(tag);
                        setTimeout(() => tag.remove(), 1500);
                    }

                    setTimeout(() => dot.remove(), 1500);
                }""",
                [x, y, label],
            )
        except Exception:
            pass

    def execute_action(
        self,
        action: str,
        points: list[tuple[float, float]],
        drag_delta: tuple[float, float] | None = None,
        text: str | None = None,
        submit_selector: str | None = None,
        frame_selector: str | None = None,
        img_size: tuple[float, float] = (1280.0, 800.0),
        target_box: dict[str, float] | None = None,
    ) -> None:
        assert self.page is not None
        img_w, img_h = img_size
        scope = self._scope(frame_selector)

        if action == "click":
            for idx, (px, py) in enumerate(points, start=1):
                abs_x, abs_y = self._to_page_coords(px, py, img_w, img_h, target_box)
                self._mark_point(abs_x, abs_y, f"click {idx}")
                self.page.mouse.move(abs_x, abs_y, steps=8)
                self.page.mouse.click(abs_x, abs_y, delay=60)

        elif action == "type":
            if points:
                abs_x, abs_y = self._to_page_coords(points[0][0], points[0][1], img_w, img_h, target_box)
                self._mark_point(abs_x, abs_y, "type")
                self.page.mouse.move(abs_x, abs_y, steps=8)
                self.page.mouse.click(abs_x, abs_y, delay=60)
            if text is not None:
                self.page.keyboard.type(text, delay=45)

        elif action == "drag":
            if not points or not drag_delta:
                raise ValueError("Acțiunea 'drag' necesită 'points[0]' și 'drag_delta'.")
            start_x, start_y = self._to_page_coords(points[0][0], points[0][1], img_w, img_h, target_box)
            dx, dy = drag_delta
            self._mark_point(start_x, start_y, "drag start")
            self.page.mouse.move(start_x, start_y, steps=8)
            self.page.mouse.down()
            steps = 12
            for step in range(1, steps + 1):
                cur_x = start_x + dx * (step / steps)
                cur_y = start_y + dy * (step / steps)
                self.page.mouse.move(cur_x, cur_y)
                if self.debug_visuals:
                    time.sleep(0.03)
            self._mark_point(start_x + dx, start_y + dy, "drag end")
            self.page.mouse.up()

        elif action == "wait":
            self.page.wait_for_timeout(1500)

        elif action == "noop":
            pass

        else:
            raise ValueError(f"Acțiune nesuportată: {action}")

        if submit_selector:
            scope.locator(submit_selector).first.click(timeout=5000)

    def save_debug_snapshot(self, challenge_id: str, attempt: int, tag: str) -> None:
        if self.page:
            path = self.artifacts_dir / f"{challenge_id}_try{attempt}_{tag}.png"
            try:
                self.page.screenshot(path=str(path), full_page=False)
            except Exception:
                pass

    def get_frame(self, frame_selector: str) -> Frame | None:
        assert self.page is not None
        loc = self.page.frame_locator(frame_selector).owner
        return loc.content_frame()