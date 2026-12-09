import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

PINNED_MODEL = "openai/gpt-oss-120b"
NON_RETRYABLE_STATUS = {400, 401, 403, 404}


class PermanentAPIError(RuntimeError):
    """Raised on permanent HTTP 400/401/403/404 errors that must not be retried."""


def compute_config_hash(*parts: str) -> str:
    payload = "\n---\n".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def read_csv_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def resolve_groq_model(api_key: str) -> str:
    if not api_key:
        raise PermanentAPIError("GROQ_API_KEY is not set.")

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "PehlaKadamBot/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        available = {m["id"] for m in json.loads(resp.read().decode("utf-8")).get("data", [])}

    if PINNED_MODEL in available:
        return PINNED_MODEL

    raise PermanentAPIError(
        f"Pinned model '{PINNED_MODEL}' is unavailable on this Groq project. "
        f"Available models: {sorted(available)}"
    )


def call_groq_json(
    system_prompt: str,
    user_prompt: str,
    model_id: str,
    temperature: float = 0.0,
    max_retries: int = 3,
    timeout: int = 30,
) -> tuple[str, dict]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise PermanentAPIError("GROQ_API_KEY is not set.")

    url = "https://api.groq.com/openai/v1/chat/completions"
    body = json.dumps(
        {
            "model": model_id,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "PehlaKadamBot/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return content, {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            }
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:180]
            if exc.code in NON_RETRYABLE_STATUS:
                raise PermanentAPIError(f"Non-retryable HTTP {exc.code}: {detail}") from exc
            last_err = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            wait_s = (
                float(retry_after)
                if retry_after and retry_after.replace(".", "", 1).isdigit()
                else 1.5 * attempt
            )
            print(f"  [WARN] HTTP {exc.code} ({detail}) on attempt {attempt}/{max_retries}, sleeping {wait_s:.1f}s")
            if attempt < max_retries:
                time.sleep(wait_s)
        except Exception as exc:
            last_err = exc
            wait_s = 1.5 * attempt
            print(f"  [WARN] Request error ({exc}) on attempt {attempt}/{max_retries}, sleeping {wait_s:.1f}s")
            if attempt < max_retries:
                time.sleep(wait_s)

    raise RuntimeError(f"Groq request failed after {max_retries} attempts: {last_err}")