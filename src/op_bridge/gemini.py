"""Bounded Google audio requests. Standard library only; also runs as a child process."""
from __future__ import annotations

import base64
import datetime
import json
from pathlib import Path
import sys
from typing import Any
import urllib.error
import urllib.request

from op_bridge.hearing import problems
from op_bridge.keys import read_key

# US dollars per million tokens, in and out, as PRICING_URL had them on PRICING_CHECKED (3.8 flash until the end of 2026: see rates)
RATES = {"gemini-3.8-flash": (0.75, 3.75), "gemini-3.1-pro-preview": (2.0, 12.0), "gemini-helium": (1.5, 7.5),
         "gemini-4-hydrogen": (1.5, 7.5), "gemini-4-neon": (3.0, 15.0), "gemini-4-carbon": (4.0, 20.0)}
MODELS = tuple(RATES)
DEFAULT_MODEL = "gemini-4-carbon"        # the best of the six on the owner's sounds and kits (docs/listening.md)
PRICING_URL = "https://aistudio.google.com/docs/pricing"
PRICING_CHECKED = "2026-12-22"
MAX_RESPONSE_BYTES = 262144


def api_key(home):
    """The saved key, read anew each time."""
    key = read_key(home, "GEMINI_API_KEY")
    if not key or any(c.isspace() for c in key):
        raise RuntimeError("Save GEMINI_API_KEY in op-bridge secrets.env (scripts/set-secret.sh does it)")
    return key


def status(home):
    try:
        api_key(home)
        configured, reason = True, None
    except RuntimeError as error:
        configured, reason = False, str(error)
    return {"backend": "gemini", "configured": configured, "authenticated": None,
            "local_only": False, "provider": "Google Gemini API", "default_model": DEFAULT_MODEL,
            "models": list(MODELS), "max_excerpt_seconds": 30, "reason": reason,
            "note": "No network request made. listen_to_take, and a soundcheck that hears, upload the excerpt to Google and may incur charges."}


def rates(model: str, today: datetime.date | None = None) -> tuple[float, float]:
    """What a model costs now, in US dollars per million tokens in and out: 3.8 flash doubles with the year 2027."""
    into, out = RATES[model]
    return (2 * into, 2 * out) if model == "gemini-3.8-flash" and (today or datetime.date.today()) >= datetime.date(2027, 1, 1) else (into, out)


def estimate_cost(model, usage, today=None):
    """Published standard-tier rates, not an account bill; no caching or tools are used."""
    into, out = rates(model, today)
    prompt = usage.get("promptTokenCount")
    output = usage.get("candidatesTokenCount", 0)
    thinking = usage.get("thoughtsTokenCount", 0)
    total = usage.get("totalTokenCount")
    if any(type(v) is not int or v < 0 for v in (prompt, output, thinking, total)):
        return None
    # Include hidden thinking or other output tokens even if their breakdown is absent.
    billable_output = max(output + thinking, total - prompt)
    return {"usd": round((prompt * into + billable_output * out) / 1_000_000, 8),
            "input_tokens": prompt, "output_including_thinking_tokens": billable_output,
            "input_usd_per_million": into, "output_usd_per_million": out,
            "pricing_checked": PRICING_CHECKED, "pricing_url": PRICING_URL,
            "note": "Estimate from published standard-tier rates; excludes tax and account-specific credits."}


def parse_response(payload: Any, model: str, schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """Google's reply as the bridge keeps it. With a schema the text has to be JSON of that shape and comes back parsed as
    `answer`, in place of `observations`. One that is not stays there as it came, is not mended, and makes the reply unusable."""
    if not isinstance(payload, dict) or not isinstance(payload.get("usageMetadata", {}), dict):
        raise RuntimeError("Google returned an invalid audio response")
    candidates = payload.get("candidates", [])
    if not isinstance(candidates, list) or len(candidates) > 1:
        raise RuntimeError("Google returned an unexpected number of candidates")
    candidate = candidates[0] if candidates else {}
    if not isinstance(candidate, dict):
        raise RuntimeError("Google returned an invalid audio candidate")
    content = candidate.get("content", {})
    if not isinstance(content, dict) or not isinstance(content.get("parts", []), list):
        raise RuntimeError("Google returned invalid audio content")
    parts = content.get("parts", [])
    if any(not isinstance(p, dict) for p in parts):
        raise RuntimeError("Google returned invalid audio parts")
    observations = ("" if schema else "\n").join(p["text"] for p in parts            # JSON may be cut anywhere, inside a word too
                                                 if not p.get("thought") and isinstance(p.get("text"), str)).strip()
    finish = candidate.get("finishReason", "NO_CANDIDATE")
    usable = finish == "STOP" and bool(observations)
    assessment = ("Fallible audio-model observations; verify consequential musical claims."
                  if usable else "No complete description. Partial output is not a reliable review; no automatic retry was made.")
    answer, misfits = _read_answer(observations, schema) if usable and schema else (None, [])
    if misfits:
        usable, assessment = False, f"The answer does not have the shape that was asked for: {'; '.join(misfits[:3])}. It is not used; no automatic retry was made."
    usage = payload.get("usageMetadata", {})
    return {"backend": "gemini", "provider": "Google Gemini API", "model_id": model,
            "model_version": payload.get("modelVersion"), "observations": "" if answer else observations[:20_000],
            **({"answer": answer} if schema else {}),
            "usable": usable, "finish_reason": finish, "usage": usage,
            "estimated_cost": estimate_cost(model, usage), "assessment": assessment}


def _read_answer(text: str, schema: dict[str, Any]) -> tuple[Any, list[str]]:
    """The answer a JSON text holds, None when it does not fit the schema, and what does not fit."""
    try:
        answer = json.loads(text)
    except (ValueError, RecursionError) as error:           # the second for brackets in brackets, ten thousand deep
        return None, [f"it is not JSON ({error})"]
    misfits = problems(answer, schema)
    return None if misfits else answer, misfits


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def generate(home: str, excerpt: str | Path, question: str, model: str, max_tokens: int, timeout_seconds: float,
             system: str | None = None, schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """Send an excerpt and a question to a model, once. `system` tells it what it hears and how to go about it, `schema` gives
    the answer its shape (hearing.py has both for the questions the bridge asks). Their names in the request are those Google's
    own Python SDK 2.31 uses."""
    if model not in MODELS or type(max_tokens) is not int or not 256 <= max_tokens <= 4096:
        raise ValueError("Unsupported Gemini model or output budget")
    audio = Path(excerpt).read_bytes()
    if len(audio) > 2_000_000:
        raise ValueError("Gemini excerpt exceeds the upload limit")
    payload = {"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(audio).decode("ascii")}},
        {"text": question}]}],
        "generationConfig": {"maxOutputTokens": max_tokens, "candidateCount": 1,
                             "thinkingConfig": {"thinkingLevel": "LOW"},
                             **({"responseMimeType": "application/json", "responseSchema": schema} if schema else {})},
        **({"systemInstruction": {"parts": [{"text": system}]}} if system else {})}
    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent",
        data=json.dumps(payload).encode(),
        headers={"x-goog-api-key": api_key(home), "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout_seconds) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        hints = {400: "Check key validity and model/request support" + (", or ask for a simpler answer: Google refuses a schema it finds too complex." if schema else "."),
                 401: "Check the saved API key.", 403: "Check the key's project permissions.",
                 404: "The selected model is unavailable.",
                 429: "Check the project's billing, quota or rate limit."}
        raise RuntimeError(f"Google audio request failed (HTTP {error.code}). "
                           + hints.get(error.code, "No automatic retry was made.")) from None
    except (urllib.error.URLError, OSError, ValueError):
        # Never echo request objects, authentication headers or arbitrary provider error bodies.
        raise RuntimeError("Google audio network request failed or timed out; no automatic retry was made") from None
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RuntimeError("Google audio response exceeded the size limit")
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeError):
        raise RuntimeError("Google returned invalid JSON") from None
    return parse_response(payload, model, schema)


def main():
    try:
        request = json.load(sys.stdin)
        result = generate(request["home"], request["audio_path"], request["question"],
                          request["model"], request["max_tokens"], request["timeout_seconds"], request["system"], request["schema"])
        print(json.dumps({"type": "result", **result}, allow_nan=False, ensure_ascii=False), flush=True)     # escaped, a long answer would not fit on the line
    except (RuntimeError, ValueError) as error:
        print(json.dumps({"type": "error", "message": str(error)}), flush=True)
    except Exception:
        print(json.dumps({"type": "error", "message": "Google audio adapter failed"}), flush=True)


if __name__ == "__main__":
    main()
