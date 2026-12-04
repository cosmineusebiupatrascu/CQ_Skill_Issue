from dataclasses import dataclass, field
from typing import Any, Literal

ActionType = Literal["click", "type", "drag", "wait", "noop"]


@dataclass
class ChallengePayload:
    challenge_id: str
    url: str
    screenshot_path: str
    element_box: dict[str, float] | None = None  # {"x": ..., "y": ..., "width": ..., "height": ...}
    frame_offset: dict[str, float] = field(default_factory=lambda: {"x": 0.0, "y": 0.0})
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentDecision:
    subtype: str  # normal, text, click, rotate, cloudflare, recaptcha_v2, recaptcha_v3, mt_captcha
    action: ActionType
    points: list[tuple[float, float]] = field(default_factory=list)  # coordonate relative la imaginea capturată
    drag_delta: tuple[float, float] | None = None  # (dx, dy)
    text: str | None = None
    submit_selector: str | None = None
    confidence: float = 0.0


@dataclass
class ExecutionResult:
    challenge_id: str
    subtype: str
    attempt: int
    status: Literal["solved", "retry", "failed", "timeout"]
    duration_ms: int
    error: str | None = None