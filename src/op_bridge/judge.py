"""Who ranks sounds against a request in words: rules in code, which always work, or Jev (TypeSafe.ai, text only, hosted), which
reads a sound's descriptors and measurements and scores how well it fits on a rubric. sound_search asks it about its rolls."""
from __future__ import annotations

import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any

from . import session
from .jobs import check
from .keys import read_key
from .sounds import local_rank

JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_TIMEOUT = 15.0           # seconds one Jev request may take
JEV_WORKERS = 4              # Jev requests in flight at once while ranking
JEV_TYPICAL_SECONDS = 3.0    # what one request usually takes: the server's estimate for turning a long ranking into a job

LEGEND = {
    "attack_ms": "time from note-on to the level peak; under 15 is instant, over 150 is a swell",
    "sustain_ratio_db": "level at the end of a 1 second hold minus the peak; near 0 sustains, below -20 has died away",
    "release_ms": "time to fall 40 dB after note-off",
    "centroid_hz": "spectral centre of mass: under 400 dark, 400-1200 warm, 1200-3000 bright, above harsh or glassy",
    "odd_even_db": "odd minus even harmonic energy: above +6 hollow like a square or clarinet, below -3 even-rich",
    "harmonics_above_minus40db": "how many harmonics are audible: 1-2 pure, 8+ rich",
    "inharmonic_share": "energy between harmonics: above 0.2 bell-like, above 0.35 metallic or FM",
    "flatness": "noise-likeness of the spectrum: above 0.08 noisy",
    "brightness_change": "sustain brightness over attack brightness: below 0.6 a filter closes, above 1.6 it opens",
    "level_mod_hz": "rate of any tremolo or pulsing", "brightness_mod_hz": "rate of any wobble or filter sweep",
    "width": "stereo width 0-1", "bands": "energy shares: sub <100 Hz, low 100-400, mid 400-2k, high 2k-8k, air >8k",
}

MATCH_RUBRIC = ["does not fit the request at all", "shares one trait with the request but the overall character is wrong",
                "partly fits: right role or right tone, not both", "fits well with a small mismatch", "exactly what the request describes"]


def judge_mode() -> str:
    try:
        from .session import Config
        mode = Config.load().judge
    except Exception:
        mode = "auto"
    return mode if mode in ("auto", "local", "jev") else "auto"


def jev_available() -> bool:
    """True when Jev may be called: a key is present and the configured mode allows it."""
    mode = judge_mode()
    if mode == "local":
        return False
    has_key = bool(read_key(session.HOME, "TYPESAFE_API_KEY"))
    if mode == "jev" and not has_key:
        raise RuntimeError("judge mode is 'jev' but TYPESAFE_API_KEY is not set; store it with scripts/set-secret.sh or switch the mode with: op-bridge judge auto")
    return has_key


def active_judge() -> str:
    try:
        return "jev" if jev_available() else "local"
    except RuntimeError:
        return "jev (key missing)"


def _state(candidate: dict[str, Any]) -> dict[str, Any]:
    keep = {k: v for k, v in candidate.items() if k in ("engine", "name", "root", "playable", "tags", "roles", "descriptors", "summary", "measured", "per_register", "human_note", "metadata_source")}
    keep["legend"] = LEGEND
    return keep


def jev_ask(candidate: dict[str, Any], questions: dict[str, Any], timeout: float = JEV_TIMEOUT) -> dict[str, Any] | None:
    key = read_key(session.HOME, "TYPESAFE_API_KEY")
    if not key:
        return None
    body = {"state": _state(candidate), "model": read_key(session.HOME, "TYPESAFE_MODEL") or "jev-latest", "questions": questions}
    req = urllib.request.Request(JEV_URL, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            answers = json.load(r)["answers"]
        return {q: a for q, a in answers.items() if q in questions and isinstance(a, dict)}
    except Exception:       # no connection, no time, or something that is not an answer: the caller ranks without Jev
        return None


def _number(value: Any) -> float | None:
    """A finite number, or None for anything else a judge may send."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def jev_match(candidate: dict[str, Any], request: str, timeout: float = JEV_TIMEOUT) -> float | None:
    """How well a candidate fits the request, 0 to 1; None when Jev gave no usable answer."""
    q = {"match": {"type": "score", "instructions": f"How well does this sound fit the request: \"{request}\"? Judge from its descriptors, measurements, engine and name.", "criteria": MATCH_RUBRIC}}
    score = _number((jev_ask(candidate, q, timeout=timeout) or {}).get("match", {}).get("score"))
    return None if score is None else max(0.0, min(1.0, score / (len(MATCH_RUBRIC) - 1)))


def expected_rank_seconds(n: int) -> float:
    """How long ranking n candidates should take: nothing with the local rules; with Jev one typical request per batch of
    JEV_WORKERS candidates, which is what the server uses to turn a long ranking into a job."""
    if n <= 0 or not jev_available():
        return 0.0
    return math.ceil(n / JEV_WORKERS) * JEV_TYPICAL_SECONDS + 0.5


def rank(candidates: list[dict[str, Any]], criteria: str, top: int = 5, deadline: float | None = None, cancel=None,
         progress=lambda text: None) -> dict[str, Any]:
    """Best candidates for a request: {"judge": "jev"|"local", "ranked": [(score, candidate)...]}.
    With Jev the match questions go out JEV_WORKERS at a time, each within JEV_TIMEOUT and within `deadline` (a
    time.monotonic() value, so a tool call stays inside its limit); when a request fails or the deadline passes, the
    local rules rank instead and "fallback" says why. `cancel` (a job's event) stops the wait between answers and
    `progress` hears which answer is awaited."""
    why = None
    if jev_available() and candidates:
        matches, why = _jev_matches(candidates, criteria, deadline, cancel, progress)
        if matches is not None:
            return {"judge": "jev", "ranked": sorted(zip(matches, candidates), key=lambda x: -x[0])[:top]}
    return {"judge": "local", "ranked": local_rank(candidates, criteria)[:top], **({"fallback": why} if why else {})}


def _match_by(candidate: dict[str, Any], criteria: str, deadline: float | None) -> float | None:
    """One candidate's match within what is left of the deadline; None, like a failed request, when nothing is left."""
    timeout = JEV_TIMEOUT if deadline is None else min(JEV_TIMEOUT, deadline - time.monotonic())
    if timeout <= 0.05:
        return None
    return jev_match(candidate, criteria, timeout=timeout)


def _jev_matches(candidates: list[dict[str, Any]], criteria: str, deadline: float | None, cancel, progress) -> tuple[list[float] | None, str | None]:
    """Jev's match for every candidate, JEV_WORKERS requests in flight at a time: (matches, None), or (None, why) as soon
    as one request fails or runs out of time. Requests still in flight then end on their own timeouts, unwaited."""
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=JEV_WORKERS, thread_name_prefix="op-bridge-jev")
    try:
        futures = [pool.submit(_match_by, c, criteria, deadline) for c in candidates]
        matches = []
        for i, fut in enumerate(futures):
            check(cancel)
            progress(f"waiting for Jev on sound {i + 1} of {len(candidates)}")
            try:
                m = fut.result(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()) + 1.0)
            except FutureTimeout:
                m = None
            if m is None:
                allowed = f", {deadline - started:.0f} s allowed" if deadline is not None else ""
                return None, (f"Jev gave no answer for sound {i + 1} of {len(candidates)} ({time.monotonic() - started:.0f} s in{allowed}); "
                              "ranked by the local rules instead")
            matches.append(m)
        return matches, None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
