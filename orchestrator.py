import time
from typing import Callable
from browser_runner import BrowserRunner
from contracts import AgentDecision, ChallengePayload, ExecutionResult


class CaptchaOrchestrator:
    def __init__(
        self,
        runner: BrowserRunner,
        solve_fn: Callable[[ChallengePayload, int], AgentDecision],
        verify_fn: Callable[[BrowserRunner], bool],
        max_retries: int = 2,
    ):

        self.runner = runner
        self.solve_fn = solve_fn
        self.verify_fn = verify_fn
        self.max_retries = max_retries

    def run_challenge(
        self,
        challenge_id: str,
        url: str,
        target_selector: str | None = None,
        img_size: tuple[float, float] = (1280.0, 800.0),
    ) -> ExecutionResult:

        start_time = time.perf_counter()
        last_subtype = "unknown"
        last_error: str | None = None

        for attempt in range(1, self.max_retries + 2):  # 1 inițial + max_retries
            try:
                shot_path, box = self.runner.capture_target(
                    challenge_id=f"{challenge_id}_a{attempt}",
                    selector=target_selector,
                )
                payload = ChallengePayload(
                    challenge_id=challenge_id,
                    url=url,
                    screenshot_path=shot_path,
                    element_box=box,
                )

                decision = self.solve_fn(payload, attempt)
                last_subtype = decision.subtype

                # Cazuri speciale bazate pe sesiune/așteptare (ex. cloudflare / recaptcha_v3)
                if decision.subtype in {"cloudflare", "recaptcha_v3"} and attempt > self.max_retries:
                    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
                    self.runner.save_debug_snapshot(challenge_id, attempt, "session_limit")
                    return ExecutionResult(
                        challenge_id=challenge_id,
                        subtype=last_subtype,
                        attempt=attempt,
                        status="timeout",
                        duration_ms=elapsed_ms,
                        error="Limita de încercări atinsă pentru provocarea de sesiune.",
                    )

                self.runner.execute_action(
                    action=decision.action,
                    points=decision.points,
                    drag_delta=decision.drag_delta,
                    text=decision.text,
                    submit_selector=decision.submit_selector,
                    img_size=img_size,
                    target_box=box,
                )

                if self.runner.page:
                    self.runner.page.wait_for_timeout(600)

                if self.verify_fn(self.runner):
                    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
                    return ExecutionResult(
                        challenge_id=challenge_id,
                        subtype=last_subtype,
                        attempt=attempt,
                        status="solved",
                        duration_ms=elapsed_ms,
                    )

                last_error = "Verificarea nu a confirmat trecerea provocării."
                self.runner.save_debug_snapshot(challenge_id, attempt, "not_verified")

            except Exception as exc:
                last_error = str(exc)
                self.runner.save_debug_snapshot(challenge_id, attempt, "exception")

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        return ExecutionResult(
            challenge_id=challenge_id,
            subtype=last_subtype,
            attempt=self.max_retries + 1,
            status="failed",
            duration_ms=elapsed_ms,
            error=last_error,
        )