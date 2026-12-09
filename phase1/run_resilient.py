"""Checkpointed, rate-limit-aware runner for the synthetic recommendation study.

Put this file beside study.py. It imports the current study.py so it uses your
existing API User-Agent and evaluation prompt fixes without overwriting them.
Run: python3 run_resilient.py --run-model model_a.json --save a_results.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError

import study


def load_existing(path: Path, model: str, config_version: str, expected_ids: set[str]) -> dict:
    if not path.exists():
        return {}
    previous = study.read_jsonl(path)
    saved = {}
    for result in previous:
        case_id = result.get("id")
        if case_id in saved or case_id not in expected_ids:
            raise ValueError(f"Unexpected or duplicate case ID in {path}: {case_id}")
        if result.get("model") != model or result.get("model_config_version", "1") != config_version:
            raise ValueError(
                f"Existing file {path} uses another model/configuration. "
                "Choose a new --save filename instead of mixing results."
            )
        saved[case_id] = result
    return saved


def is_daily_limit(message: str) -> bool:
    s = message.lower()
    return any(term in s for term in (
        "requests per day", "tokens per day", "rpd", "tpd", "daily limit", "per day"
    ))


def invoke_with_retry(case, cfg, max_retries: int):
    for attempt in range(max_retries + 1):
        try:
            return study.invoke(case, cfg)
        except HTTPError as exc:
            if exc.code != 429 and not (500 <= exc.code < 600):
                raise
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 429 and is_daily_limit(body):
                raise RuntimeError(
                    "Groq reports a daily rate limit. All completed cases are saved. "
                    "Run this same command after your quota resets."
                ) from None
            retry_header = exc.headers.get("Retry-After") if exc.headers else None
            try:
                retry_seconds = float(retry_header) if retry_header else None
            except (TypeError, ValueError):
                retry_seconds = None
            delay = max(1.0, retry_seconds) if retry_seconds is not None else min(
                120.0, (15.0 if exc.code == 429 else 5.0) * (2 ** attempt)
            )
            if attempt == max_retries or delay > 180:
                raise RuntimeError(
                    f"HTTP {exc.code} persists or needs a long reset. "
                    "Completed responses are saved; rerun the same command later."
                ) from None
            print(
                f"HTTP {exc.code} at {case['id']}; waiting {delay:.1f}s "
                f"before retry {attempt + 1}/{max_retries}...",
                flush=True,
            )
            time.sleep(delay)
        except (URLError, ConnectionError, TimeoutError) as exc:
            # The TCP/TLS connection can be reset or time out before we get an
            # HTTP response. Treat it as transient, just like HTTP 5xx.
            # A response may have been generated server-side before a reset,
            # but only successfully received results are written to disk.
            if attempt == max_retries:
                raise RuntimeError(
                    f"Network failure at {case['id']} persisted after "
                    f"{max_retries} retries. Completed cases remain saved; "
                    "rerun this same command to resume."
                ) from exc
            delay = min(60.0, 5.0 * (2 ** attempt))
            print(
                f"Network connection issue at {case['id']} "
                f"({type(exc).__name__}); waiting {delay:.1f}s "
                f"before retry {attempt + 1}/{max_retries}...",
                flush=True,
            )
            time.sleep(delay)


def run(cfg_path: Path, save_path: Path, pause: float, max_retries: int):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    items, _ = study.cases()
    expected_ids = {item["id"] for item in items}
    existing = load_existing(save_path, cfg["model"], cfg.get("config_version", "1"), expected_ids)
    print(f"{len(existing)} already saved; {len(items) - len(existing)} remaining.", flush=True)
    if len(existing) == len(items):
        print(f"All {len(items)} results already in {save_path}.")
        return
    # Open in append mode, never silently overwrite a checkpoint.
    with save_path.open("a", encoding="utf-8") as out:
        for index, case in enumerate(items, 1):
            if case["id"] in existing:
                continue
            result = invoke_with_retry(case, cfg, max_retries)
            out.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            out.flush()
            os.fsync(out.fileno())
            print(f"Saved {index}/{len(items)} {case['id']}", flush=True)
            # Note: the API's per-minute token limit may need a longer pause.
            if index < len(items) and pause > 0:
                time.sleep(pause)
    print(f"Completed all {len(items)} cases. Results saved to {save_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-model", required=True, type=Path)
    parser.add_argument("--save", required=True, type=Path)
    parser.add_argument("--pause", type=float, default=8.0, help="Seconds between calls (default: 8)")
    parser.add_argument("--max-retries", type=int, default=6)
    args = parser.parse_args()
    if args.pause < 0 or args.max_retries < 0:
        parser.error("--pause and --max-retries must be nonnegative")
    run(args.run_model, args.save, args.pause, args.max_retries)
