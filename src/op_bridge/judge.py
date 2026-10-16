"""Ranking judges, composed in code.

The local judge is rule based and always available. The Jev judge (TypeSafe.ai, text only, hosted) answers typed
questions about a sound's descriptors and measurements. Two kinds of questions are used:

* taxonomy questions that do not depend on the request (role, character, envelope class, register): asked once per
  sound and cached in the sound index;
* one match question that embeds the request, scored on a concrete rubric.

The ranking is a weighted composite of the match score and the taxonomy probabilities the request implies. The
weights, the rubric and the option descriptions are all here, where they can be read and tuned."""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any

from .jobs import check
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

TAXONOMY = {
    "role": {"type": "choice", "instructions": "What musical role does this sound serve best?",
             "criteria": {"bass": "low register, strong fundamental, holds a bassline", "keys": "chordal comping, plucked or struck, decays",
                          "pad": "sustained, soft attack, sits behind a mix", "lead": "sustained and forward, carries a melody",
                          "pluck": "very short bright hit, arpeggios", "drone": "sustained with slow movement, texture",
                          "fx": "noisy, inharmonic or unpitched, sound design", "percussive": "short hit with no sustain"}},
    "character": {"type": "choice", "instructions": "How would a musician describe its tone?",
                  "criteria": {"dark": "dull, little high end", "warm": "rounded, mellow, present mids", "bright": "clear highs, open",
                               "harsh": "aggressive, buzzy or grating highs", "glassy": "pure, bell-like clarity", "gritty": "noisy, distorted or lo-fi"}},
    "envelope": {"type": "choice", "instructions": "How does its loudness evolve while a key is held?",
                 "criteria": {"plucked": "instant attack, quick decay", "struck": "instant attack, medium decay", "sustained": "holds steady",
                              "swelling": "fades in slowly", "pulsing": "throbs or wobbles"}},
    "register": {"type": "choice", "instructions": "Where does it sit best?",
                 "criteria": {"low": "bass register", "mid": "middle register", "high": "upper register", "wide": "works across registers"}},
}

MATCH_RUBRIC = ["does not fit the request at all", "shares one trait with the request but the overall character is wrong",
                "partly fits: right role or right tone, not both", "fits well with a small mismatch", "exactly what the request describes"]

WEIGHTS = {"match": 0.55, "role": 0.2, "character": 0.15, "envelope": 0.1}

REQUEST_HINTS = {
    "role": {"bass": ["bass", "sub", "808", "low end"], "keys": ["keys", "rhodes", "piano", "comp", "chords", "organ"], "pad": ["pad", "strings", "ambient", "bed"],
             "lead": ["lead", "melody", "solo"], "pluck": ["pluck", "arp", "arpeggio", "stab"], "drone": ["drone", "texture"], "fx": ["fx", "noise", "riser", "sound design"],
             "percussive": ["hit", "percussive", "perc"]},
    "character": {"dark": ["dark", "dull", "muffled"], "warm": ["warm", "mellow", "soft", "lo-fi", "lofi", "vintage"], "bright": ["bright", "clear", "shiny"],
                  "harsh": ["harsh", "aggressive", "buzzy", "acid"], "glassy": ["glassy", "bell", "crystal"], "gritty": ["gritty", "dirty", "distorted", "crunchy"]},
    "envelope": {"plucked": ["pluck", "plucky", "short"], "struck": ["struck", "piano", "keys"], "sustained": ["sustained", "held", "long", "pad", "drone"],
                 "swelling": ["swell", "slow attack", "fade in"], "pulsing": ["pulsing", "wobble", "tremolo", "throb"]},
}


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
    has_key = bool(os.environ.get("TYPESAFE_API_KEY"))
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
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        return None
    body = {"state": _state(candidate), "model": os.environ.get("TYPESAFE_MODEL", "jev-latest"), "questions": questions}
    req = urllib.request.Request(JEV_URL, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r).get("answers")
    except Exception:
        return None


def jev_taxonomy(candidate: dict[str, Any]) -> dict[str, Any] | None:
    """Request-independent classification, meant to be cached in the index: {question: {choice, confidence, probabilities}}."""
    ans = jev_ask(candidate, TAXONOMY)
    if not ans:
        return None
    return {q: {"choice": a.get("choice"), "confidence": a.get("confidence"), "probabilities": a.get("probabilities")} for q, a in ans.items()}


def jev_match(candidate: dict[str, Any], request: str, timeout: float = JEV_TIMEOUT) -> tuple[float, float] | None:
    """(score 0-1, confidence) for how well the candidate fits the request."""
    q = {"match": {"type": "score", "instructions": f"How well does this sound fit the request: \"{request}\"? Judge from its descriptors, measurements, engine and name.", "criteria": MATCH_RUBRIC}}
    ans = jev_ask(candidate, q, timeout=timeout)
    if not ans or "match" not in ans:
        return None
    a = ans["match"]
    return float(a.get("score", 0.0)) / (len(MATCH_RUBRIC) - 1), float(a.get("confidence", 0.0))


def implied(request: str) -> dict[str, str]:
    """Which taxonomy options a plain request asks for, by keyword; missing dimensions carry no weight."""
    q = request.lower()
    out: dict[str, str] = {}
    for dim, opts in REQUEST_HINTS.items():
        for opt, words in opts.items():
            if any(w in q for w in words):
                out[dim] = opt; break
    return out


def composite(match: float | None, taxonomy: dict[str, Any] | None, wants: dict[str, str]) -> float:
    """Weighted combination; weights of missing pieces are redistributed to what is available."""
    parts: dict[str, float] = {}
    if match is not None:
        parts["match"] = match
    if taxonomy:
        for dim, opt in wants.items():
            probs = (taxonomy.get(dim) or {}).get("probabilities") or {}
            if probs:
                parts[dim] = float(probs.get(opt, 0.0))
    if not parts:
        return 0.0
    total_w = sum(WEIGHTS[k] for k in parts)
    return sum(WEIGHTS[k] * v for k, v in parts.items()) / total_w


def jev_score(candidate: dict[str, Any], criteria: str) -> float | None:
    """One-number fit used by tests and simple callers: the composite of a fresh match and any cached taxonomy."""
    m = jev_match(candidate, criteria)
    if m is None:
        return None
    return composite(m[0], candidate.get("taxonomy"), implied(criteria))


def expected_rank_seconds(n: int) -> float:
    """How long ranking n candidates should take: nothing with the local rules; with Jev one typical request per batch of
    JEV_WORKERS candidates, which is what the server uses to turn a long ranking into a job."""
    if n <= 0 or not jev_available():
        return 0.0
    return math.ceil(n / JEV_WORKERS) * JEV_TYPICAL_SECONDS + 0.5


def rank(candidates: list[dict[str, Any]], criteria: str, top: int = 5, deadline: float | None = None, cancel=None,
         progress=lambda text: None) -> dict[str, Any]:
    """Best candidates for a request: {"judge": "jev"|"local", "wants": {...}, "ranked": [(score, candidate)...]}.
    With Jev the match questions go out JEV_WORKERS at a time, each within JEV_TIMEOUT and within `deadline` (a
    time.monotonic() value, so a tool call stays inside its limit); when a request fails or the deadline passes, the
    local rules rank instead and "fallback" says why. `cancel` (a job's event) stops the wait between answers and
    `progress` hears which answer is awaited."""
    wants = implied(criteria)
    if jev_available() and candidates:
        matches, why = _jev_matches(candidates, criteria, deadline, cancel, progress)
        if matches is not None:
            scored = [(composite(m[0], c.get("taxonomy"), wants), c) for m, c in zip(matches, candidates)]
            scored.sort(key=lambda x: -x[0])
            return {"judge": "jev", "wants": wants, "ranked": scored[:top]}
        return {"judge": "local", "wants": wants, "ranked": local_rank(candidates, criteria)[:top], "fallback": why}
    return {"judge": "local", "wants": wants, "ranked": local_rank(candidates, criteria)[:top]}


def _match_by(candidate: dict[str, Any], criteria: str, deadline: float | None) -> tuple[float, float] | None:
    """One candidate's match within what is left of the deadline; None, like a failed request, when nothing is left."""
    timeout = JEV_TIMEOUT if deadline is None else min(JEV_TIMEOUT, deadline - time.monotonic())
    if timeout <= 0.05:
        return None
    return jev_match(candidate, criteria, timeout=timeout)


def _jev_matches(candidates: list[dict[str, Any]], criteria: str, deadline: float | None, cancel, progress) -> tuple[list | None, str | None]:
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
