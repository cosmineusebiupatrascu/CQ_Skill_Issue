from pathlib import Path
import re
import time
import torch
from playwright.sync_api import Page
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from contracts import AgentDecision

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SAFETENSORS_PATH = BASE_DIR / "models" / "Qwen2.5-1.5B-Instruct.safetensors"
DEFAULT_MODEL_DIR = BASE_DIR / "models" / "Qwen2.5-1.5B-Instruct"
MODEL_REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct"

DEFAULT_INPUT_SELECTOR = "#text-captcha-field"
DEFAULT_CHECK_SELECTOR = 'button:has-text("Check"), button[type="submit"], input[type="submit"]'

_PREFIX_RE = re.compile(
    r"^(?:the\s+answer\s+is|answer\s*:|răspuns(?:ul)?\s*(?:este|:)?|it\s+is)\s+",
    flags=re.IGNORECASE,
)


def clean_short_answer(raw_text: str, max_len: int = 60) -> str:
    if not raw_text:
        return ""
    line = raw_text.strip().splitlines()[0].strip()
    line = _PREFIX_RE.sub("", line).strip().strip("\"'`.,!?;:()[]")
    if len(line) > max_len:
        line = line[:max_len].rsplit(" ", 1)[0].strip()
    return line


class QwenTextCaptchaSolver:
    def __init__(
        self,
        safetensors_path: str | Path = DEFAULT_SAFETENSORS_PATH,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        model_id: str = MODEL_REPO_ID,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        dir_path = Path(model_dir)
        weights_path = Path(safetensors_path)

        if dir_path.is_dir() and (dir_path / "config.json").exists():
            self.tokenizer = AutoTokenizer.from_pretrained(dir_path, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                dir_path,
                dtype=dtype,
                local_files_only=True,
            ).to(self.device)
        else:
            if not weights_path.is_file():
                raise FileNotFoundError(f"Safetensors file not found: {weights_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            config = AutoConfig.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_config(config).to(dtype=dtype, device=self.device)
            state_dict = load_file(str(weights_path), device=self.device)
            model.load_state_dict(state_dict, strict=False)
            self.model = model

        self.model_path = str(weights_path if weights_path.is_file() else dir_path)
        self.model.eval()

    def solve_question(self, question: str, max_new_tokens: int = 16) -> str:
        q = (question or "").strip()
        if not q:
            return ""

        messages = [
            {
                "role": "system",
                "content": (
                    "Output ONLY the exact concise answer (word, number, or short phrase). "
                    "No explanation, no full sentences, no punctuation."
                ),
            },
            {"role": "user", "content": q},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return clean_short_answer(decoded)


def make_text_captcha_decision(
    solver: QwenTextCaptchaSolver,
    question: str,
    submit_selector: str | None = None,
) -> AgentDecision:
    t0 = time.perf_counter()
    answer = solver.solve_question(question)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[text_captcha] {elapsed_ms:.1f} ms | q={question!r} -> ans={answer!r}")

    return AgentDecision(
        subtype="text",
        action="type",
        points=[(0.0, 0.0)],
        text=answer,
        submit_selector=submit_selector,
        confidence=0.85 if answer else 0.0,
    )


def apply_text_captcha_decision(
    page: Page,
    decision: AgentDecision,
    input_selector: str = DEFAULT_INPUT_SELECTOR,
    check_selector: str = DEFAULT_CHECK_SELECTOR,
) -> bool:
    answer = (decision.text or "").strip()
    if not answer:
        print("[text_captcha] empty answer, skip typing")
        return False

    input_loc = page.locator(input_selector).first
    input_loc.wait_for(state="visible", timeout=5000)
    input_loc.scroll_into_view_if_needed()
    input_loc.fill("")
    input_loc.fill(answer)

    target_btn_selector = decision.submit_selector or check_selector
    btn_loc = page.locator(target_btn_selector).first
    btn_loc.wait_for(state="visible", timeout=5000)
    btn_loc.scroll_into_view_if_needed()
    btn_loc.click()

    print(f"[text_captcha] submitted answer={answer!r} via {target_btn_selector!r}")
    return True