"""What one note of a sound sounds like, and how a part gets into a sound's range.

The measurements and tags of one held note serve audition, sound_search and the soundcheck (soundcheck.py); what the bridge knows
about each sound is on its card (cards.py).
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import analysis as an

AUDIBLE_LOW, AUDIBLE_HIGH = 24, 96          # C1 (33 Hz) to C7 (2.1 kHz) fundamentals: the useful musical range
SAMPLER_SPAN = 12                            # a sample keeps its character within an octave of its root


def midi_from_hz(hz: float) -> int:
    return int(round(69 + 12 * math.log2(hz / 440.0)))


def octaves_into(midis: Sequence[int], low: int, high: int) -> int:
    """The octaves (in semitones) that bring most of a part's notes into a range: the fewest that do."""
    return min((0, 12, -12, 24, -24, 36, -36), key=lambda shift: (sum(not low <= m + shift <= high for m in midis), abs(shift)))


# --------------------------------------------------------------------------- classification

@dataclass
class SoundFeatures:
    peak_db: float
    attack_ms: float | None
    sustain_ratio_db: float           # level at the end of the hold minus the peak (0 = full sustain, very negative = decayed)
    release_ms: float | None
    centroid_hz: float
    centroid_motion: float            # relative spread of the centroid during the hold (movement, LFO, FX)
    level_motion_db: float            # peak-to-peak wobble of the level during the sustained part
    bands: dict[str, float]           # sub, low, mid, high, air energy fractions
    flatness: float
    harmonicity_db: float             # prominence of the played fundamental
    width: float                      # 1 - |L/R correlation|
    pitch_error_cents: float | None   # measured fundamental versus the played note


def level_curve(audio: np.ndarray, sr: int, window_ms: float, step_ms: float) -> np.ndarray:
    """How loud a sound is, all its channels together, in dBFS: the RMS of the `window_ms` around every `step_ms` of it."""
    n, step = int(sr * window_ms / 1000), int(sr * step_ms / 1000)
    power = np.square(audio, dtype=np.float64).reshape(len(audio), -1).mean(axis=1)
    summed = np.concatenate([[0.0], np.cumsum(np.pad(power, (n // 2, n)))])
    at = np.arange(0, len(audio), step)
    return 10.0 * np.log10(np.maximum(summed[at + n] - summed[at], 0.0) / n + 1e-14)


def attack_ms(x: np.ndarray, sr: int, on: int, off: int) -> float:
    """How long a note takes to speak: until holding it twice as long would make it less than 3 dB louder. Up a straight ramp that
    is when it comes within 3 dB of the top, but an echo or a room that goes on filling, a chorus or a tremolo does not count as
    attack. It runs from the onset, not from the key at sample `on`: the Field sounds 2 to 15 ms after it, now sooner and now
    later. Where no onset is found that soon, because what rang before hides it, it runs from 8 ms after the key."""
    onset = an.onset_sample(x[: min(off, on + int(0.02 * sr))], sr, start=max(0, on - int(0.01 * sr)))
    level = level_curve(x[on + int(0.008 * sr) if onset is None else onset: off], sr, 5.0, 1.0)
    loud = max(level.max(initial=-140.0) - 12.0, an.rms_db(x[max(0, on - int(0.05 * sr)): on]) + 3.0)
    return next((float(ms) for ms, now in enumerate(level) if now >= loud and level[ms: ms + max(ms, 10) + 1].max() < now + 3.0), 0.0)


def measure(audio: np.ndarray, sr: int, on: int, off: int, midi: int) -> SoundFeatures:
    """Features of one held note: `audio` is frames x 2, `on`/`off` the note-on and note-off sample indices."""
    x = audio[:, :2].mean(axis=1) if audio.ndim == 2 else audio
    hold = x[on: off]
    tail = x[off: off + int(3.0 * sr)]
    t, lev = an.envelope_db(hold, sr, 5.0)
    if len(lev) == 0:
        return SoundFeatures(-120, None, 0, None, 0, 0, 0, {}, 0, -60, 0, None)
    pk = float(lev.max())
    late = float(lev[int(len(lev) * 0.8):].mean())
    sustain = round(late - pk, 1)
    rel = None
    tt, tl = an.envelope_db(tail, sr, 10.0)
    if len(tl):
        base = float(tl[0])
        below = np.nonzero(tl < base - 40.0)[0]
        rel = round(float(tt[below[0]] * 1000.0), 0) if len(below) else None
    body = hold[int(0.08 * sr):] if len(hold) > int(0.2 * sr) else hold
    cent = an.spectral_centroid_series(body, sr)[1]
    centroid = float(np.median(cent)) if len(cent) else 0.0
    motion = float((np.percentile(cent, 90) - np.percentile(cent, 10)) / max(1.0, centroid)) if len(cent) else 0.0
    st, sl = an.envelope_db(body, sr, 50.0)
    level_motion = float(np.percentile(sl, 95) - np.percentile(sl, 5)) if len(sl) > 4 else 0.0
    spec = np.abs(np.fft.rfft(body * np.hanning(len(body)))) ** 2 if len(body) > 1024 else np.zeros(2)
    freqs = np.fft.rfftfreq(len(body), 1 / sr) if len(body) > 1024 else np.zeros(2)
    tot = float(spec.sum()) + 1e-12
    bands = {n: round(float(spec[(freqs >= lo) & (freqs < hi)].sum() / tot), 3) for n, lo, hi in (("sub", 0, 100), ("low", 100, 400), ("mid", 400, 2000), ("high", 2000, 8000), ("air", 8000, 22050))}
    sel = (freqs >= 100) & (freqs <= 12000)
    flat = float(np.exp(np.mean(np.log(spec[sel] + 1e-12))) / (spec[sel].mean() + 1e-12)) if sel.any() else 0.0
    harm = float(an.note_prominence(body, sr, [midi], harmonics=1)[midi]) if len(body) > 2048 else -60.0
    if audio.ndim == 2 and audio.shape[1] >= 2:
        L, R = audio[on: off, 0], audio[on: off, 1]
        corr = float(np.corrcoef(L, R)[0, 1]) if L.std() > 1e-6 and R.std() > 1e-6 else 1.0
        width = round(1.0 - abs(corr), 3)
    else:
        width = 0.0
    err = None
    if harm > 6:
        expected = 440.0 * 2 ** ((midi - 69) / 12)
        band = (freqs > expected * 0.94) & (freqs < expected * 1.06)
        if band.any():
            f0 = float(freqs[band][int(np.argmax(spec[band]))])
            err = round(1200 * math.log2(f0 / expected), 0)
    return SoundFeatures(round(pk, 1), attack_ms(x, sr, on, off), sustain, rel, round(centroid), round(motion, 3), round(level_motion, 1), bands, round(flat, 3), round(harm, 1), width, err)


TONES = ((350.0, "dark"), (1100.0, "warm"), (3000.0, "bright"), (math.inf, "very bright"))        # up to which spectral centroid in Hz


def tone_of(centroid_hz: float) -> str:
    return next(tone for hz, tone in TONES if centroid_hz < hz)


def tags_for(f: SoundFeatures) -> dict[str, Any]:
    """Plain-language descriptors a model can use, from one note's features."""
    tags: list[str] = []
    b = f.bands or {}
    # register / timbre
    tags.append("dark" if b.get("sub", 0) + b.get("low", 0) > 0.7 else tone_of(f.centroid_hz))
    if b.get("sub", 0) > 0.3:
        tags.append("sub-heavy")
    if b.get("air", 0) > 0.15:
        tags.append("airy")
    # envelope
    if f.attack_ms is not None and f.attack_ms > 120:
        tags.append("slow attack")
    elif f.attack_ms is not None and f.attack_ms < 15:
        tags.append("instant attack")
    if f.sustain_ratio_db > -6:
        tags.append("sustained")
    elif f.sustain_ratio_db > -20:
        tags.append("decaying")
    else:
        tags.append("short")
    if f.release_ms is not None:
        tags.append("long release" if f.release_ms > 900 else "medium release" if f.release_ms > 250 else "short release")
    # texture
    if f.flatness > 0.08 or (f.harmonicity_db < 4 and f.flatness > 0.03):
        tags.append("noisy")
    elif f.harmonicity_db < 8:
        tags.append("inharmonic")
    else:
        tags.append("harmonic")
    if f.centroid_motion > 0.35 or f.level_motion_db > 6:
        tags.append("moving")
    else:
        tags.append("static")
    if f.width > 0.4:
        tags.append("wide stereo")
    if f.pitch_error_cents is not None and abs(f.pitch_error_cents) > 40:
        tags.append(f"detuned {int(f.pitch_error_cents):+d} cents")
    # roles
    roles: list[str] = []
    sustained = f.sustain_ratio_db > -8
    if "sub-heavy" in tags or (f.centroid_hz < 350 and f.harmonicity_db > 8):
        roles.append("bass")
    if ("slow attack" in tags or sustained) and "noisy" not in tags and f.centroid_hz < 3500:
        roles.append("pad")
    if f.attack_ms is not None and f.attack_ms < 25 and -25 < f.sustain_ratio_db < -6 and "harmonic" in tags:
        roles += ["keys", "pluck"]
    if sustained and f.centroid_hz > 800 and "harmonic" in tags:
        roles.append("lead")
    if "moving" in tags and sustained:
        roles.append("drone")
    if "noisy" in tags or "inharmonic" in tags:
        roles.append("fx")
    if f.sustain_ratio_db < -25 and (f.release_ms or 0) < 300:
        roles.append("percussive")
    return {"tags": tags, "roles": sorted(set(roles)) or ["unclassified"]}


# --------------------------------------------------------------------------- which of several fits a request

# What a request word also asks for, in the index's own words. Hyphens are written as spaces throughout (see phrases).
SYNONYMS = {
    "bass": ["sub", "sub heavy", "dark"], "pad": ["sustained", "slow attack", "wide stereo"], "keys": ["pluck", "instant attack", "decaying", "harmonic"],
    "rhodes": ["keys", "warm", "decaying"], "lead": ["bright", "sustained"], "pluck": ["short", "instant attack"], "dark": ["warm"], "bright": ["very bright", "airy"],
    "warm": ["dark"], "moving": ["drone"], "noisy": ["fx"], "texture": ["drone", "moving", "noisy", "fx"], "drone": ["sustained", "moving"],
    "percussive": ["short"], "sustained": ["pad"], "lofi": ["warm", "dark", "keys"], "lo fi": ["warm", "dark", "keys"], "chill": ["warm", "pad", "keys"]}
# Other words for one of the index's tags: these also count when a request refuses them ("no noise").
SAME_TAG = {"noise": "noisy", "hiss": "noisy", "movement": "moving", "motion": "moving", "wide": "wide stereo", "stereo": "wide stereo", "sub": "sub heavy", "swell": "slow attack", "bell": "bell like"}
_REFUSAL = re.compile(r"\b(not|no(?=-)|non|never|less|isn't|no|nothing|without|avoid|don't want|anything but|except(?: for)?)\b[\s-]*(.*?)(?=$|[,;.:!?()]|\b(?:but|and|with|just|only)\b)")
# These refuse a quality: "less bright keys" and "a not too dark pad" still ask for the keys and the pad. "No harsh lead" refuses the lead.
_OF_A_QUALITY = ("not", "non", "never", "less", "isn't")
_INSTRUMENTS = set("bass keys key pad lead pluck drone fx texture rhodes piano organ string brass guitar voice vocal choir chord melody arp stab bell synth sound "
                   "tone one drum kit kick snare hat hihat hi-hat clap tom rim cymbal crash ride shaker percussion".split())
_DEGREES = {"too", "so", "that", "as"}
_NOT_A_QUALITY = {"a", "an", "the", "any", "another", "or", "nor", "of", "much", "many"} | _DEGREES
_ENDINGS = ("s", "es", "er", "ier", "est", "ish", "y", "ed", "ing", "th")


def _is_instrument(word: str) -> bool:
    return word in _INSTRUMENTS or word.removesuffix("s") in _INSTRUMENTS


def _still_wanted(refused: list[str]) -> int | None:
    """Where the instrument stands in the words after a refusal that is about its quality: 1 in "bright synth keys", 3 in "too
    bright a pad". None where the instrument itself is refused: "like a pad", "bass or a lead", "kick drum"."""
    for i in range(1, len(refused)):
        at = i - 2 if refused[i - 1] in ("a", "an") else i - 1          # where its quality would be
        if not _is_instrument(refused[i]) or at < 0 or refused[at] in _NOT_A_QUALITY or _is_instrument(refused[at]):
            continue
        if refused[at - 1] in _DEGREES if at == i - 2 else at > 0 or refused[0] not in ("like", "really", "quite", "exactly"):
            return i
    return None


def split_request(request: str) -> tuple[str, str]:
    """What a request asks for and what it refuses: "a pad, not dark or noisy, with movement" gives "a pad, , with movement" and
    "dark or noisy". A refusal runs to the next punctuation mark, to but, and, with, just or only, or, where it is about a
    quality, to the instrument that has it: "less bright keys" gives "keys" and "bright"."""
    refused = []

    def leave(m: re.Match) -> str:
        words = m[2].split()
        wanted = _still_wanted(words) if m[1] in _OF_A_QUALITY or m[0].startswith("no-") else None
        refused.append(" ".join(words[:wanted]))
        return " ".join(["", *words[wanted:], ""]) if wanted else " "

    q = re.sub(r"\s[-\u2013\u2014]+\s", ", ", request.lower().replace("\u2019", "'"))
    return _REFUSAL.sub(leave, q), ", ".join(refused)


def phrases(text: str) -> set[str]:
    """Every run of one to three words, hyphens read as spaces, each also without a common ending of its last word: "darker pads"
    holds dark and pad. Only whole words count: there is no sub in "subtle" and no hit in "white"."""
    out: set[str] = set()
    for clause in re.split(r"[^\w\s'#-]+", text.lower()):
        words = clause.replace("-", " ").split()
        for i in range(len(words)):
            for j in range(i + 1, min(i + 3, len(words)) + 1):
                run = " ".join(words[i:j])
                out.add(run)
                out.update(run[:-len(e)] for e in _ENDINGS if words[j - 1].endswith(e) and len(words[j - 1]) - len(e) >= 3)
    return out


def _label(tag: Any) -> str:
    """A tag as phrases() would hold it, without a measured value: "sub-heavy" -> "sub heavy", "detuned -45 cents" -> "detuned"."""
    return re.sub(r"\s*[+-]?\d[\d.]*\s*(?:cents|hz)$", "", str(tag or "").lower()).replace("-", " ").strip()


def local_rank(candidates: list[dict[str, Any]], query: str) -> list[tuple[float, dict[str, Any]]]:
    """Rule-based ranking of index entries against a free-text request: a point for every tag, descriptor, role, engine or name
    word it asks for, directly or through SYNONYMS, two off for one it refuses ("not dark"), one off for a plain contradiction.
    The optional Jev judge replaces this when configured."""
    asked, refused = (phrases(part) for part in split_request(query))
    for have in (asked, refused):
        have |= {SAME_TAG[w] for w in have & SAME_TAG.keys()}
    wanted = (asked | {s for w in asked & SYNONYMS.keys() for s in SYNONYMS[w]}) - refused
    out = []
    for c in candidates:
        labels = {_label(t) for t in [*c.get("tags", []), *c.get("roles", []), *c.get("descriptors", []), c.get("engine"), *str(c.get("name") or "").split()]} - {""}
        score = float(len(labels & wanted)) - 2.0 * sum(label.removeprefix("very ") in refused for label in labels)
        if "dark" in wanted and labels & {"bright", "very bright"}:
            score -= 1.0
        if "bright" in wanted and "dark" in labels:
            score -= 1.0
        out.append((score, c))
    out.sort(key=lambda x: -x[0])
    return out


# --------------------------------------------------------------------------- deeper timbre measurements

def harmonic_profile(x: np.ndarray, sr: int, midi: int, max_h: int = 12) -> dict[str, Any]:
    """Harmonic structure at the played pitch: odd/even balance, richness, tilt, inharmonicity."""
    if len(x) < 4096:
        return {}
    n = 1 << 16
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w, n=n)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / sr)
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    levels = []
    harm_energy = 0.0
    for h in range(1, max_h + 1):
        f = f0 * h
        if f >= sr / 2:
            break
        band = (freqs >= f * 0.985) & (freqs <= f * 1.015)
        if not band.any():
            break
        e = float(spec[band].max())
        levels.append(e); harm_energy += float(spec[band].sum())
    if not levels or levels[0] <= 0:
        return {}
    ref = max(levels)
    db = [10 * math.log10(l / ref + 1e-12) for l in levels]
    odd = sum(levels[i] for i in range(0, len(levels), 2))
    even = sum(levels[i] for i in range(1, len(levels), 2))
    odd_even_db = round(10 * math.log10((odd + 1e-12) / (even + 1e-12)), 1)
    rich = sum(1 for d in db if d > -40)
    # tilt: dB per octave of the harmonic peaks (linear fit against log2 of harmonic number)
    xs = np.log2(np.arange(1, len(db) + 1)); ys = np.array(db)
    tilt = float(np.polyfit(xs, ys, 1)[0]) if len(db) > 2 else 0.0
    # inharmonicity: energy between harmonics, within the band up to the last harmonic, relative to harmonic energy
    top = f0 * (len(levels) + 0.5)
    sel = (freqs > f0 * 0.7) & (freqs < top)
    total = float(spec[sel].sum()) + 1e-12
    inharm = round(max(0.0, 1.0 - harm_energy / total), 3)
    return {"odd_even_db": odd_even_db, "harmonics_above_minus40db": rich, "tilt_db_per_octave": round(tilt, 1), "inharmonic_share": inharm}


def modulation_rate(series: np.ndarray, hop_s: float, least: float, lo: float = 0.4, hi: float = 14.0) -> tuple[float | None, float]:
    """How often a level or brightness series goes up and down, in Hz, and how much it is like itself one period later (0-1).
    None when it swings by less than `least`, and when it does not repeat: a knee, a swell or a closing filter moves once."""
    if len(series) < 16:
        return None, 0.0
    # remove the slow trend of the note itself (decay, swell) so only real modulation remains
    n = len(series); xs = np.arange(n)
    s = series - np.polyval(np.polyfit(xs, series, 2), xs)
    if np.percentile(s, 95) - np.percentile(s, 5) < least:
        return None, 0.0
    spec, freqs = np.abs(np.fft.rfft(s * np.hanning(n), 4 * n)), np.fft.rfftfreq(4 * n, hop_s)
    seconds = n * hop_s
    sel = (freqs >= max(lo, 2.0 / seconds)) & (freqs <= hi)             # at least two full cycles inside the window
    if not sel.any():
        return None, 0.0
    rate = float(freqs[sel][int(np.argmax(spec[sel]))])
    lag, cycles = 1.0 / (rate * hop_s), rate * seconds
    lags = {k for p in ((lag, 2 * lag) if cycles >= 5.0 else (lag,)) for k in (math.floor(p), math.ceil(p))}   # a fast one has few points to a period
    alike = max(float(np.dot(s[:-k], s[k:]) / (np.linalg.norm(s[:-k]) * np.linalg.norm(s[k:]) + 1e-12)) for k in lags)
    if alike < (0.6 if cycles >= 3.0 else 0.85):                        # over two or three cycles a single bump looks much like a wave
        return None, 0.0
    return round(rate, 2), round(alike, 2)


def measure_deep(audio: np.ndarray, sr: int, on: int, off: int, midi: int) -> dict[str, Any]:
    """The basic features plus harmonic structure, transient, brightness change and modulation. One held note."""
    base = measure(audio, sr, on, off, midi)
    x = audio[:, :2].mean(axis=1) if audio.ndim == 2 else audio
    hold = x[on: off]
    out = dict(base.__dict__)
    if len(hold) < int(0.3 * sr):
        return out
    sustain_part = hold[int(0.25 * sr):] if len(hold) > int(0.5 * sr) else hold[len(hold) // 2:]
    out.update(harmonic_profile(sustain_part, sr, midi))
    # transient: peak level within the first 20 ms versus the peak of the whole hold
    t, lev = an.envelope_db(hold, sr, 2.0)
    if len(lev) > 12:
        out["transient_db"] = round(float(lev[:10].max() - lev.max()), 1)
    # brightness change: first 80 ms versus the sustained part, as far as the note is still there
    early, there = hold[: int(0.08 * sr)], np.nonzero(lev > lev.max() - 20)[0]
    later = sustain_part[: max(0, int((there[-1] + 1) * 0.002 * sr) - (len(hold) - len(sustain_part)))]
    if len(early) > 2048 and len(later) > 4096:
        _, c1 = an.spectral_centroid_series(early, sr, nperseg=1024)
        _, c2 = an.spectral_centroid_series(later, sr)
        if len(c1) and len(c2):
            out["brightness_change"] = round(float(np.median(c2) / max(1.0, np.median(c1))), 2)   # >1 opens, <1 closes
    # modulation of level and brightness during the sustain
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    window = 2 * max(1, round(0.01 * f0)) / f0                          # about 20 ms, in whole periods: a part of one more would beat
    st, sl = an.envelope_db(sustain_part, sr, 1000.0 * window)
    rate, strength = modulation_rate(np.array(sl), window, least=1.0)                           # dB
    frame = 2048 if f0 * 2048 / sr >= 4 else 4096          # some four periods, or the frame itself makes a low note's brightness waver
    ct, cent = an.spectral_centroid_series(sustain_part, sr, frame)
    if len(ct) > 1:
        hop = frame / 2 / sr                                # its frame step; gaps where nothing sounded are bridged
        crate, cstrength = modulation_rate(np.interp(np.arange(ct[0], ct[-1] + hop / 2, hop), ct, cent), hop, least=0.05 * float(np.median(cent)))
    else:
        crate, cstrength = None, 0.0
    out["level_mod_hz"] = rate; out["level_mod_strength"] = strength
    out["brightness_mod_hz"] = crate; out["brightness_mod_strength"] = cstrength
    return out


def characterize(audio: np.ndarray, sr: int, on: int, off: int, midi: int) -> dict[str, Any]:
    """One held note measured and put into words: its features, descriptors, tags and role suggestions."""
    deep = measure_deep(audio, sr, on, off, midi)
    return {"features": deep, "descriptors": describe(deep), **tags_for(SoundFeatures(**{k: deep[k] for k in SoundFeatures.__dataclass_fields__}))}


def describe(f: dict[str, Any]) -> list[str]:
    """Musician vocabulary from the deep features. Each word has a stated rule."""
    d: list[str] = []
    cent = f.get("centroid_hz", 0) or 0
    atk = f.get("attack_ms"); sus = f.get("sustain_ratio_db", 0) or 0; rel = f.get("release_ms")
    oe = f.get("odd_even_db"); rich = f.get("harmonics_above_minus40db"); inh = f.get("inharmonic_share", 0) or 0
    flat = f.get("flatness", 0) or 0; bc = f.get("brightness_change"); tr = f.get("transient_db")
    # envelope
    if atk is not None and atk > 200: d.append("swelling")
    elif atk is not None and atk > 60: d.append("soft attack")
    elif tr is not None and tr > -3 and atk is not None and atk < 15: d.append("plucky")
    if sus > -4: d.append("sustaining")
    elif sus > -18: d.append("decaying")
    else: d.append("short")
    if rel is not None and rel > 1200: d.append("long tail")
    # character
    if flat > 0.08 or (f.get("harmonicity_db", 0) < 4 and flat > 0.03): d.append("breathy" if cent > 2500 else "noisy")
    elif inh > 0.35: d.append("metallic")
    elif inh > 0.18: d.append("bell-like")
    if oe is not None and oe > 6: d.append("hollow")
    elif oe is not None and oe < -3: d.append("even-rich")
    if rich is not None:
        if rich <= 2: d.append("pure")
        elif rich >= 8: d.append("rich")
    tone = tone_of(cent)
    d.append(tone if tone != "very bright" else "glassy" if (rich or 0) <= 3 else "harsh")
    if bc is not None:
        if bc < 0.6: d.append("filter closes")
        elif bc > 1.6: d.append("filter opens")
    if f.get("level_mod_hz"): d.append(f"pulsing {f['level_mod_hz']:g} Hz")
    if f.get("brightness_mod_hz"): d.append(f"sweeping {f['brightness_mod_hz']:g} Hz")
    if (f.get("width") or 0) > 0.4: d.append("wide")
    if f.get("pitch_error_cents") is not None and abs(f["pitch_error_cents"]) > 40: d.append("detuned")
    return d
