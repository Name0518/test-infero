"""Send one chat completion to an OpenAI-compatible endpoint (e.g. Infero).

Env vars: BASE_URL (e.g. https://api.infero.xyz/v1), API_KEY, MODEL (e.g. deepseek-v4-flash).
Retries up to 2 times (3 attempts total) with exponential backoff on 429 / 5xx
and on network errors. One Idempotency-Key is reused across attempts so a retry
is not billed twice. Prints the reply, latency, token usage and serving provider.
"""
import os
import sys
import time
import uuid
import random

import requests

MAX_RETRIES = 2
BASE_DELAY = 1.0  # seconds; doubles each retry, plus jitter


def get_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        sys.exit(f"Missing environment variable: {name}")
    return value


def backoff_delay(attempt: int, retry_after: str | None) -> float:
    # Respect Retry-After (seconds) when the server sends it.
    if retry_after and retry_after.isdigit():
        return float(retry_after)
    return BASE_DELAY * (2 ** attempt) + random.uniform(0, 0.25)


def main() -> None:
    base_url = get_env("BASE_URL").rstrip("/")
    api_key = get_env("API_KEY")
    model = get_env("MODEL")
    prompt = " ".join(sys.argv[1:]) or "Say hello in one short sentence."

    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Idempotency-Key": str(uuid.uuid4()),  # same key on every retry
    }
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}

    for attempt in range(MAX_RETRIES + 1):
        start = time.perf_counter()
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=60)
        except requests.RequestException as exc:  # network error or timeout
            if attempt == MAX_RETRIES:
                sys.exit(f"Request failed after {attempt + 1} attempts: {exc}")
            delay = backoff_delay(attempt, None)
            print(f"Network error ({exc}); retrying in {delay:.1f}s", file=sys.stderr)
            time.sleep(delay)
            continue
        latency = time.perf_counter() - start

        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == MAX_RETRIES:
                sys.exit(f"HTTP {resp.status_code} after {attempt + 1} attempts: {resp.text[:200]}")
            delay = backoff_delay(attempt, resp.headers.get("Retry-After"))
            print(f"HTTP {resp.status_code}; retrying in {delay:.1f}s", file=sys.stderr)
            time.sleep(delay)
            continue

        if not resp.ok:  # other 4xx (e.g. 401, 400): retrying will not help
            sys.exit(f"HTTP {resp.status_code}: {resp.text[:200]}")

        data = resp.json()
        usage = data.get("usage", {})
        print(data["choices"][0]["message"]["content"])
        print(f"\nlatency: {latency:.2f}s")
        print(
            f"tokens: prompt={usage.get('prompt_tokens')} "
            f"completion={usage.get('completion_tokens')} total={usage.get('total_tokens')}"
        )
        provider = resp.headers.get("x-infero-provider")
        if provider:
            print(f"served by: {provider}")
        return


if __name__ == "__main__":
    main()