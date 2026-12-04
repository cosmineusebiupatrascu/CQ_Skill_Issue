import argparse
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlparse
from playwright.sync_api import Page
from main import CaptchaAgentController, default_verify

DEMO_INDEX_URL = "https://2captcha.com/demo"

DEFAULT_TARGET_PATTERNS: list[str] = [
    "recaptcha-v2",
    "recaptcha-v3",
    "turnstile",
    "cloudflare",
    "mtcaptcha",
    "normal",
    "click",
    "text",
    "rotate",
]


def _normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def filter_demo_urls(
    urls: list[str],
    include_substrings: list[str] | None = None,
    exclude_substrings: list[str] | None = None,
) -> list[str]:
    patterns = (
        DEFAULT_TARGET_PATTERNS
        if include_substrings is None
        else [s.strip() for s in include_substrings if s.strip()]
    )

    selected = list(urls)
    if patterns:
        norm_patterns = [_normalize_token(p) for p in patterns if _normalize_token(p)]
        ordered: list[str] = []
        for pat in norm_patterns:
            for u in selected:
                norm_path = _normalize_token(urlparse(u).path)
                if pat in norm_path and u not in ordered:
                    ordered.append(u)
        selected = ordered

    if exclude_substrings:
        norm_exc = [_normalize_token(s) for s in exclude_substrings if s.strip()]
        selected = [
            u
            for u in selected
            if not any(ex in _normalize_token(urlparse(u).path) for ex in norm_exc)
        ]

    return selected


def collect_demo_links(page: Page, base_url: str = DEMO_INDEX_URL) -> list[str]:
    hrefs: list[str] = page.evaluate(
        """() => Array.from(document.querySelectorAll('a[href]'))
            .map(a => a.getAttribute('href') || '')
            .filter(Boolean)"""
    )
    seen: set[str] = set()
    urls: list[str] = []

    for href in hrefs:
        full_url = urljoin(base_url, href).split("#")[0].rstrip("/")
        parsed = urlparse(full_url)
        if (
            parsed.netloc.endswith("2captcha.com")
            and parsed.path.startswith("/demo/")
            and len(parsed.path) > len("/demo/")
            and full_url not in seen
        ):
            seen.add(full_url)
            urls.append(full_url)

    return urls


def run_navigation(
    index_url: str = DEMO_INDEX_URL,
    out_dir: str = "artifacts_demo_nav",
    visual_model_path: str | None = None,
    headless: bool = False,
    max_retries: int = 1,
    limit: int | None = None,
    return_to_index: bool = True,
    keep_open: bool = False,
    include_slugs: list[str] | None = None,
    exclude_slugs: list[str] | None = None,
) -> list[dict]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ctrl = CaptchaAgentController(
        out_dir=str(out_path),
        headless=headless,
        slow_mo=120,
        max_retries=max_retries,
        visual_model_path=visual_model_path,
        verify_fn=default_verify,
    )

    results: list[dict] = []
    try:
        print(f"[nav] Deschid pagina principală: {index_url}")
        ctrl.goto(index_url, wait_ms=1500)
        print(f"[nav] Pagina curentă: {ctrl.page.url}")

        all_urls = collect_demo_links(ctrl.page, index_url)
        print(f"[nav] Link-uri /demo/ găsite în DOM: {len(all_urls)}")

        demo_urls = filter_demo_urls(
            all_urls,
            include_substrings=include_slugs,
            exclude_substrings=exclude_slugs,
        )
        if limit is not None:
            demo_urls = demo_urls[:limit]

        print(f"[nav] Pagini demo selectate ({len(demo_urls)}): {demo_urls}")

        for idx, demo_url in enumerate(demo_urls, start=1):
            slug = urlparse(demo_url).path.strip("/").replace("/", "_")
            challenge_id = f"{idx:02d}_{slug}"
            print(f"\n[{idx}/{len(demo_urls)}] Navighez către: {demo_url}")

            try:
                ctrl.goto(demo_url, wait_ms=1200)
                detected = ctrl.detect()
                print(f"[nav] Detectat inițial: kind={detected.kind} ({detected.notes})")

                exec_res = ctrl.solve_current(challenge_id=challenge_id)
                row = {
                    "index": idx,
                    "challenge_id": challenge_id,
                    "url": demo_url,
                    "detected_kind": detected.kind,
                    "status": exec_res.status,
                    "subtype": exec_res.subtype,
                    "attempt": exec_res.attempt,
                    "duration_ms": exec_res.duration_ms,
                    "error": exec_res.error,
                }
            except Exception as exc:
                row = {
                    "index": idx,
                    "challenge_id": challenge_id,
                    "url": demo_url,
                    "detected_kind": "error",
                    "status": "error",
                    "subtype": "unknown",
                    "attempt": 0,
                    "duration_ms": 0,
                    "error": str(exc),
                }

            results.append(row)
            print(
                f"[nav] Finalizat {challenge_id}: status={row['status']} "
                f"subtype={row['subtype']} ({row['duration_ms']} ms)"
            )

            if return_to_index and idx < len(demo_urls):
                ctrl.goto(index_url, wait_ms=600)

            time.sleep(0.3)

        report_path = out_path / "navigation_report.json"
        report_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[nav] Raport salvat în {report_path}")
        return results
    finally:
        if keep_open:
            print("[nav] Fereastra rămâne deschisă (--keep-open). Apasă Enter în consolă pentru a închide.")
            input()
        ctrl.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Navighează și rulează testele de pe 2captcha.com/demo.")
    parser.add_argument("--url", default=DEMO_INDEX_URL, help="URL-ul paginii index")
    parser.add_argument("--out-dir", default="artifacts_demo_nav", help="Directorul pentru artefacte și raport")
    parser.add_argument("--visual-model", default=None, help="Calea către modelul clasificator vizual")
    parser.add_argument("--retries", type=int, default=1, help="Număr maxim de reîncercări per test")
    parser.add_argument("--limit", type=int, default=None, help="Limitează numărul de pagini demo rulate")
    parser.add_argument("--no-return-index", action="store_true", help="Nu revine pe /demo între teste")
    parser.add_argument("--headless", action="store_true", help="Rulează browserul fără interfață grafică")
    parser.add_argument("--keep-open", action="store_true", help="Păstrează fereastra deschisă până la Enter")
    parser.add_argument(
        "--include",
        nargs="+",
        default=None,
        help="Suprascrie lista implicită de link-uri (implicit: recaptcha v2/v3, cloudflare/turnstile, mtcaptcha, normal, click, text, rotate)",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=None,
        help="Exclude suplimentar link-urile care conțin șirurile specificate",
    )
    args = parser.parse_args()

    run_navigation(
        index_url=args.url,
        out_dir=args.out_dir,
        visual_model_path=args.visual_model,
        headless=args.headless,
        max_retries=args.retries,
        limit=args.limit,
        return_to_index=not args.no_return_index,
        keep_open=args.keep_open,
        include_slugs=args.include,
        exclude_slugs=args.exclude,
    )