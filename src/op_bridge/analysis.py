"""Audio analysis with numpy and scipy only. These are the AI's ears."""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import correlate, stft

from .notes import midi_to_name

EPS = 1e-12


def db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), EPS))


def rms_db(x: np.ndarray) -> float:
    if len(x) == 0:
        return -120.0
    return db(math.sqrt(float(np.mean(np.square(x, dtype=np.float64)))))


def peak_db(x: np.ndarray) -> float:
    if len(x) == 0:
        return -120.0
    return db(float(np.max(np.abs(x))))


def channel_levels(audio: np.ndarray) -> list[float]:
    """RMS in dBFS per channel of a frames x channels array."""
    return [rms_db(audio[:, c]) for c in range(audio.shape[1])]


def envelope_db(x: np.ndarray, sr: int, win_ms: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Short-window RMS envelope. Returns (times in seconds, level in dBFS)."""
    win = max(1, int(sr * win_ms / 1000.0))
    n = len(x) // win
    if n == 0:
        return np.zeros(0), np.zeros(0)
    frames = x[: n * win].reshape(n, win).astype(np.float64)
    lev = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + EPS)
    t = (np.arange(n) * win + win / 2) / sr
    return t, lev


def onset_sample(x: np.ndarray, sr: int, start: int = 0, rise_db: float = 12.0, floor_window_ms: float = 60.0, win_ms: float = 2.0) -> int | None:
    """First sample at or after `start` where the level rises `rise_db` above the floor measured just before `start`."""
    win = max(1, int(sr * win_ms / 1000.0))
    fw = int(sr * floor_window_ms / 1000.0)
    pre = x[max(0, start - fw): start]
    floor = rms_db(pre) if len(pre) > 0 else -90.0
    floor = max(floor, -90.0)
    thresh = floor + rise_db
    seg = x[start:]
    n = len(seg) // win
    if n == 0:
        return None
    frames = seg[: n * win].reshape(n, win).astype(np.float64)
    lev = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + EPS)
    hits = np.nonzero(lev > thresh)[0]
    if len(hits) == 0:
        return None
    return start + int(hits[0]) * win


def spectral_centroid_series(x: np.ndarray, sr: int, nperseg: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Brightness over time: (seconds, spectral centroid in Hz) of every frame that sounds. Frames 40 dB or more below the
    loudest are left out, because the centroid of a rest or a dying tail says nothing about the sound (a short kick held for
    a second would otherwise read as bright as noise), and no frame reaches past the ends, where a cut sounds like a click.
    Both arrays are empty when nothing sounds."""
    if len(x) < nperseg:
        return np.zeros(0), np.zeros(0)
    f, t, Z = stft(x.astype(np.float64), fs=sr, nperseg=nperseg, noverlap=nperseg // 2, boundary=None, padded=False)
    mag = np.abs(Z)
    level = np.sqrt((mag ** 2).sum(axis=0))
    sounds = level > max(EPS, 0.01 * float(level.max()))
    mag = mag[:, sounds]
    return t[sounds], (f[:, None] * mag).sum(axis=0) / (mag.sum(axis=0) + EPS)


def brightness(x: np.ndarray, sr: int) -> dict[str, int | None]:
    """The spectral centroid of a sound in Hz: median, lowest and highest, and at its start and end."""
    c = spectral_centroid_series(x, sr)[1]
    if len(c) == 0:
        return dict.fromkeys(("median", "min", "max", "start", "end"))
    return {"median": round(float(np.median(c))), "min": round(float(c.min())), "max": round(float(c.max())),
            "start": round(float(c[:4].mean())), "end": round(float(c[-4:].mean()))}


def note_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


SILENCE_DB = -100.0         # below this nothing sounds: an unused tape track is digital silence, the selected one has noise at -126 dB
HEARD_DB = 8.0              # a pitch counts as heard when it stands out this far from the spectrum around it


def note_prominence(x: np.ndarray, sr: int, notes: Sequence[float], harmonics: int = 3, covered: Any = -60.0) -> dict[float, Any]:
    """How far each note's fundamental, or a harmonic of it, stands out in dB above the spectrum around it; -60 when nothing
    sounds at its pitch. It needs a peak of its own within a quarter tone: the slope of a louder neighbour, which a short
    window spreads over a whole tone, is none. With HEARD_DB as the limit this heard 96 % of the notes played in 32
    takes of the real Field, and 16 % of the silent keys beside them, most of those in sounds whose pitch wobbles. A pitch
    still ringing from an earlier note, or an octave below it, does sound: this cannot tell them apart. Nor can it tell a note
    from the wobble of a louder tone within a semitone of it: `covered` is what a note gets that would count but for that."""
    n = len(x)
    if n < 2048 or rms_db(x) < SILENCE_DB:
        return {m: -60.0 for m in notes}
    size = max(1 << 16, 1 << (n - 1).bit_length())
    level = 20.0 * np.log10(np.abs(np.fft.rfft(x.astype(np.float64) * np.hanning(n), n=size)) + EPS)
    hz = np.fft.rfftfreq(size, 1.0 / sr)
    res = sr / n                                            # a steady tone fills 2 * res to either side of its pitch
    out: dict[float, float] = {}
    for m in notes:
        best, hidden = -60.0, False
        for f0 in (note_hz(m) * h for h in range(1, harmonics + 1)):
            if f0 >= sr / 2:
                break
            lo, hi = np.searchsorted(hz, (f0 - max(0.26 * f0, 4 * res), f0 + max(0.26 * f0, 4 * res)))
            off, lev = np.abs(hz[lo:hi] - f0), level[lo:hi]
            own = np.nonzero(off <= max(0.029 * f0, hz[1]))[0]
            i = own[int(np.argmax(lev[own]))]
            if lev[i] < max(lev[i - 1], lev[min(i + 1, len(lev) - 1)]):
                continue                                    # still rising where the quarter tone ends: another tone's slope
            if lev[i] < lev[off <= 0.24 * f0].max() - 30.0:
                continue                                    # within what the window of a louder neighbour leaks
            around = off > max(0.029 * f0, 1.5 * res)
            stands = float(lev[i] - np.median(lev[around if around.sum() >= 8 else off > 0.012 * f0]))
            if lev[i] < lev[off <= max(0.06 * f0, 2 * res)].max() - 3.0:
                hidden = hidden or stands >= HEARD_DB
            else:
                best = max(best, stands)
        out[m] = covered if hidden and best < HEARD_DB else best
    return out


def spectrogram_png(x: np.ndarray, sr: int, path: Any, max_hz: float = 8000.0, width: int = 1200, height: int = 400, marks: list[tuple[str, int]] | None = None,
                    log_frequency: bool = False, min_hz: float = 30.0) -> Any:
    """Write a log-magnitude spectrogram as a PNG (with Pillow) to a path or an open binary file, and return it. With log_frequency the
    vertical axis is logarithmic between min_hz and max_hz (a finer 4096-point window shows the bass) and
    frequency gridlines are drawn; otherwise the axis is linear from 0 to max_hz."""
    from PIL import Image, ImageDraw

    nperseg = 4096 if log_frequency else 1024
    f, t, Z = stft(x.astype(np.float64), fs=sr, nperseg=nperseg, noverlap=nperseg - (512 if log_frequency else 256))
    mag = 20.0 * np.log10(np.abs(Z) + EPS)
    if log_frequency:
        grid = np.geomspace(max(min_hz, f[1]), min(max_hz, f[-1]), height)
        idx = np.clip(np.searchsorted(f, grid), 0, len(f) - 1)
        mag = mag[idx][::-1]
    else:
        keep = f <= max_hz
        mag = mag[keep][::-1]  # low freqs at the bottom
    top = np.percentile(mag, 99.5)
    img = np.clip((mag - (top - 70.0)) / 70.0, 0.0, 1.0)
    img8 = (img * 255).astype(np.uint8)
    pil = Image.fromarray(img8, mode="L").resize((width, height), Image.BILINEAR)
    pil = pil.convert("RGB")
    d = ImageDraw.Draw(pil)
    total = len(x) / sr
    if total > 0:
        for s in range(int(total) + 1):
            xx = int(s / total * width)
            d.line([(xx, 0), (xx, 8)], fill=(255, 255, 255))
            d.text((xx + 2, 8), f"{s}s", fill=(255, 255, 255))
        for label, idx in marks or []:
            xx = int(idx / len(x) * width)
            d.line([(xx, 0), (xx, height)], fill=(255, 80, 80))
            d.text((xx + 2, height - 12), label, fill=(255, 80, 80))
    if log_frequency:
        lo, hi = max(min_hz, f[1]), min(max_hz, f[-1])
        for hz in (50, 100, 200, 500, 1000, 2000, 5000):
            if lo < hz < hi:
                yy = int(height - (np.log(hz) - np.log(lo)) / (np.log(hi) - np.log(lo)) * height)
                d.line([(0, yy), (width, yy)], fill=(90, 90, 160))
                d.text((width - 44, yy - 11), f"{hz if hz < 1000 else str(hz // 1000) + 'k'} Hz", fill=(150, 150, 255))
    pil.save(path, format="PNG")
    return path


BANDS: list[tuple[str, float, float]] = [("sub", 20, 60), ("bass", 60, 250), ("low_mid", 250, 500), ("mid", 500, 2000), ("presence", 2000, 5000), ("air", 5000, 20000)]


def band_levels(x: np.ndarray, sr: int) -> dict[str, float]:
    """Mean level in dBFS of six bands (sub 20-60, bass 60-250, low_mid 250-500, mid 500-2k, presence 2-5k, air 5k+)."""
    if len(x) < 4096:
        return {name: -120.0 for name, _, _ in BANDS}
    f, _, Z = stft(x.astype(np.float64), fs=sr, nperseg=4096, noverlap=4096 - 1024)
    P = (np.abs(Z) ** 2).mean(axis=1)
    P = P * (float(np.mean(x.astype(np.float64) ** 2)) / (float(P.sum()) + 1e-20))   # so the bands sum to the signal's mean-square power
    out = {}
    for name, lo, hi in BANDS:
        sel = (f >= lo) & (f < hi)
        out[name] = round(float(10 * np.log10(P[sel].sum() + 1e-12)), 1) if sel.any() else -120.0
    return out


def mix_table(audio: np.ndarray, samplerate: int, layout: Mapping[str, Sequence[int]], bpm: float | None = None) -> dict[str, Any]:
    """How the tracks of the tape stand in the mix, by their levels, from a recording of all USB channels (`layout` says which
    pair is which, as device.usb_layout does). Tracks are compared bar by bar at `bpm`, or in pieces of two seconds when no tempo
    is known. `over_tracks_db` is the main mix against the plain sum of the tracks: 3.5 dB when the master bus does nothing."""
    pairs = {name: audio[:, a - 1: b] for name, (a, b) in layout.items()}
    main = pairs.pop("main", None)
    playing = {name: pair for name, pair in pairs.items() if rms_db(pair) > SILENCE_DB}
    bar = 240.0 / bpm if bpm else 2.0
    power = {name: _band_power(pair, samplerate, bar) for name, pair in playing.items()}
    out: dict[str, Any] = {"bar_s": round(bar, 2)}
    if main is not None:
        out["main"] = {**_loudness(main, _band_power(main, samplerate, bar)), "clipped": round(float(np.mean(np.abs(main) >= 0.999)), 5),
                       "over_tracks_db": round(rms_db(main) - rms_db(sum(playing.values())), 1) if playing else None}
    out["tracks"] = {name: {**_loudness(pair, power[name]), "active": round(float(_near_top(power[name].sum(axis=2), 40).mean()), 2)}
                     for name, pair in playing.items()}
    return {**out, "silent_tracks": [name for name in pairs if name not in playing], "shared": _shared(power), "buried": _buried(power),
            "note": "this compares levels bar by bar and is not a model of the ear; a share near 0.5 is a close call"}


def _loudness(pair: np.ndarray, power: np.ndarray) -> dict[str, Any]:
    return {"rms_db": round(rms_db(pair), 1), "peak_db": round(peak_db(pair), 1),
            "bands_dbfs": {band: round(10.0 * math.log10(p), 1) for (band, _, _), p in zip(BANDS, power.mean(axis=(0, 1)))}}


def _band_power(pair: np.ndarray, sr: int, bar: float) -> np.ndarray:
    """The power of a stereo pair in the six bands, as bars x moments x bands. The bars are even pieces of so many seconds or a
    little more, a moment is a window of 93 ms, one every 46 ms. The channels are taken together, so a sound panned hard to one
    side counts in full."""
    n = min(4096, len(pair))
    windows = np.lib.stride_tricks.sliding_window_view(pair, n, axis=0)[:: max(1, n // 2)]          # moments x channels x samples, not copied
    hann, hz = np.hanning(n), np.fft.rfftfreq(n, 1.0 / sr)
    bands = [(hz >= lo) & (hz < hi) for _, lo, hi in BANDS]
    bars = max(1, int(len(pair) / sr / bar))
    power = []
    for first in np.arange(bars) * len(windows) // bars:            # one bar at a time: all spectra of a long tape would fill a gigabyte
        spectra = (np.abs(np.fft.rfft(windows[first: first + len(windows) // bars] * hann)) ** 2).mean(axis=1)
        power.append(np.stack([spectra[:, band].sum(axis=1) for band in bands], axis=1))
    return np.array(power) * 2.0 / (n * (hann ** 2).sum()) + 1e-12


def _near_top(power: np.ndarray, within_db: float) -> np.ndarray:
    """Where a course of power is no more than so many dB under its highest point."""
    return power >= power.max() * 10.0 ** (-within_db / 10.0)


def _shared(power: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Tracks that take the same place: two that are both within 6 dB of the loudest one in a band, in at least half of the bars
    where both play. A band 20 dB under all tracks together does not count; a limit in dBFS would not do, because the faders decide
    how loud a tape comes in. In sub and bass both also have to go on for half of that time, within 12 dB of their loudest moment,
    because a kick beside a bass line is how it should be. On the tapes of the Field kicks did so for a third of it at most, but
    plucked bass lines for less than half as well: two of those go unnamed."""
    if len(power) < 2:
        return []
    bars = {name: p.mean(axis=1) for name, p in power.items()}
    loudest, together = np.max(list(bars.values()), axis=0), np.sum(list(bars.values()), axis=(0, 2))[:, None]
    strong = {name: (p >= loudest / 4) & (p >= together / 100) for name, p in bars.items()}
    plays = {name: _near_top(p.sum(axis=1), 20) for name, p in bars.items()}
    out = []
    for a, b in itertools.combinations(power, 2):
        both = plays[a] & plays[b]
        for i, (band, _, _) in enumerate(BANDS):
            share = float((strong[a] & strong[b])[both, i].mean()) if both.any() else 0.0
            if share >= 0.5 and (band not in ("sub", "bass") or all(_near_top(power[name][both][:, :, i], 12).mean() >= 0.5 for name in (a, b))):
                out.append({"band": band, "tracks": [a, b], "share_of_bars": round(share, 2)})
    return out


def _buried(power: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Tracks whose own strongest band lies 10 dB or more under another track, for more than half of the time they play. It goes by
    moments and not by bars, so that a loud kick, which is over soon, buries no bass line, and leaves out what is 20 dB under a
    track's loudest: with the pauses counted, a spoken line that stood 10 dB above the chords was called buried."""
    out = []
    for a, b in itertools.permutations(power, 2):
        i, plays = int(np.argmax(power[a].sum(axis=(0, 1)))), _near_top(power[a].sum(axis=2), 20)
        under = 10.0 * np.log10(power[b][plays, i] / power[a][plays, i])
        share = float((under >= 10.0).mean())
        if share > 0.5:
            out.append({"track": a, "band": BANDS[i][0], "under": b, "by_db": round(float(np.median(under)), 1), "share_of_time": round(share, 2)})
    return out


def pitch_track(x: np.ndarray, sr: int, hop_s: float = 0.02, win_s: float = 0.05, fmin: float = 40.0, fmax: float = 2000.0, min_conf: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fundamental frequency per frame by McLeod's method: (times, f0 in Hz with 0 where unvoiced, confidence 0-1). The confidence is
    the autocorrelation over the energy of what overlaps, so a low note, of which a window holds only two periods, counts as much as
    a high one. Looking only after the first zero crossing leaves out the hump around lag zero, which outdoes the period of every
    bass note; taking the first peak within a tenth of the highest one leaves out the multiples of the period."""
    n = int(win_s * sr); h = max(1, int(hop_s * sr))
    lo = max(2, int(sr / fmax)); hi = min(n - 2, int(sr / fmin))
    size = next_fast_len(2 * n)
    ts, f0s, cs = [], [], []
    xx = x.astype(np.float64)
    for start in range(0, max(0, len(xx) - n), h):
        fr = xx[start: start + n]
        fr = fr - fr.mean()
        f0 = conf = 0.0
        if np.sqrt((fr ** 2).mean()) >= 1e-4:
            ac = np.fft.irfft(np.abs(np.fft.rfft(fr, size)) ** 2, size)[: hi + 2]
            energy = np.concatenate([[0.0], np.cumsum(fr ** 2)])
            lags = np.arange(hi + 2)
            ac = 2 * ac / (energy[n - lags] + energy[n] - energy[lags] + 1e-12)
            down = np.nonzero(ac[:hi] <= 0)[0]
            if len(down):
                first = max(lo, int(down[0]))
                seg = ac[first: hi + 1]
                bounds = np.concatenate([[0], np.nonzero(np.diff(seg > 0))[0] + 1])       # where the sign changes
                tops = np.maximum.reduceat(seg, bounds)
                k = int(np.argmax(tops >= 0.9 * tops.max()))
                i = first + bounds[k] + int(np.argmax(seg[bounds[k]: bounds[k + 1] if k + 1 < len(bounds) else None]))
                if i < hi:                                                                 # at the edge it is a slope, not a peak
                    conf = max(0.0, float(ac[i]))
                    a, b, c = ac[i - 1], ac[i], ac[i + 1]
                    den = a - 2 * b + c
                    if conf >= min_conf:
                        f0 = sr / (i + (max(-0.5, min(0.5, 0.5 * (a - c) / den)) if den != 0 else 0.0))    # parabolic refinement
        ts.append((start + n / 2) / sr); f0s.append(float(f0)); cs.append(conf)
    return np.array(ts), np.array(f0s), np.array(cs)


def pitch_summary(f0: np.ndarray, conf: np.ndarray) -> dict[str, Any]:
    """Median pitch of the voiced frames as Hz, note name and cents, with how steady it is."""
    voiced = f0[(f0 > 0) & (conf > 0)]
    if len(voiced) == 0:
        return {"voiced_fraction": 0.0, "f0_hz": None, "note": None, "cents_off": None, "stability_cents": None}
    med = float(np.median(voiced))
    midi = 69 + 12 * np.log2(med / 440.0)
    m = int(round(midi)); cents = round(float((midi - m) * 100), 0)
    spread = float(np.percentile(1200 * np.log2(voiced / med), 90) - np.percentile(1200 * np.log2(voiced / med), 10))
    return {"voiced_fraction": round(float(len(voiced) / max(1, len(f0))), 2), "f0_hz": round(med, 1), "note": midi_to_name(m), "cents_off": cents,
            "stability_cents": round(spread, 0), "min_hz": round(float(voiced.min()), 1), "max_hz": round(float(voiced.max()), 1)}


def pitch_modulation(times: np.ndarray, f0: np.ndarray, lo_hz: float = 0.5, hi_hz: float = 15.0) -> dict[str, Any]:
    """Vibrato or pitch wobble: the strongest periodic movement of the pitch, as rate in Hz and peak-to-peak depth in cents
    (None when the pitch holds too briefly or moves without a clear period). Read from the longest note, whose length is `seconds`:
    a pause between notes would shorten the time and raise the rate, and a melody would count as movement."""
    none = {"rate_hz": None, "depth_cents": None}
    voiced = np.nonzero(f0 > 0)[0]
    if len(voiced) < 20:
        return none
    run = max(_notes(voiced, 1200 * np.log2(f0[voiced])), key=len)
    frames = np.arange(run[0], run[-1] + 1)
    if len(frames) < 20:
        return none
    hop = float(np.median(np.diff(times)))
    seconds = round(len(frames) * hop, 2)
    cents = np.interp(frames, run, 1200 * np.log2(f0[run] / np.median(f0[run])))
    cents = cents - np.polyval(np.polyfit(np.arange(len(cents)), cents, 2), np.arange(len(cents)))
    n = 1 << ((len(cents) - 1).bit_length() + 2)
    w = np.hanning(len(cents))
    spec = np.abs(np.fft.rfft(cents * w, n)) * 2.0 / w.sum()      # amplitude of each sinusoidal component, in cents
    fr = np.fft.rfftfreq(n, hop)
    band = (fr >= max(lo_hz, 2.0 / seconds)) & (fr <= hi_hz)      # a period has to come round at least twice
    if not band.any():
        return none
    i = int(np.argmax(spec[band]))
    prom = float(spec[band][i] / (np.median(spec[band]) + 1e-9))
    depth = float(2 * spec[band][i])
    if prom < 6 or depth < 5:
        return {"rate_hz": None, "depth_cents": round(depth, 0), "seconds": seconds, "note": "no clear periodic pitch movement"}
    return {"rate_hz": round(float(fr[band][i]), 2), "depth_cents": round(depth, 0), "prominence": round(prom, 1), "seconds": seconds}


def _notes(frames: np.ndarray, cents: np.ndarray, flat: int = 4, change: int = 3) -> list[np.ndarray]:
    """The voiced frames cut into notes: at a pause (more than two lost frames) and where the pitch steps, that is, where it is
    level, then level again 70 or more cents away within `change` frames. A wobble or a glide is nowhere level that long."""
    cuts = [np.nonzero(np.diff(frames) > 3)[0] + 1]
    if len(cents) >= 2 * flat + change:
        w = np.lib.stride_tricks.sliding_window_view(cents, flat)
        level, mid = np.ptp(w, axis=1) < 30, np.median(w, axis=1)
        gap = flat + change
        cuts.append(np.nonzero(level[:-gap] & level[gap:] & (np.abs(mid[gap:] - mid[:-gap]) > 70))[0] + flat + change // 2)
    return np.split(frames, np.unique(np.concatenate(cuts)))


def resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    """Audio (frames, or frames x channels) at another sample rate; the same array when it already has it."""
    if int(sr) == int(target):
        return x
    from scipy.signal import resample_poly
    g = math.gcd(int(sr), int(target))
    return resample_poly(x, int(target) // g, int(sr) // g, axis=0)


def beside(mix: np.ndarray, parts: list[np.ndarray]) -> np.ndarray:
    """What a mix holds beside some of its parts (all frames x 2): each side less as much of every part as fits it best."""
    rest = mix.astype(np.float64)
    for side in (0, 1):
        a = np.stack([p[:, side] for p in parts], axis=1).astype(np.float64) if parts else np.zeros((len(mix), 0))
        rest[:, side] -= a @ np.linalg.lstsq(a.T @ a, a.T @ rest[:, side], rcond=None)[0]
    return rest


def _level_steps(x: np.ndarray, sr: int) -> np.ndarray:
    """The level of a mono sound in steps of 10 ms."""
    n = int(sr / 100)
    m = len(x) // n
    return np.sqrt((np.asarray(x[: m * n], np.float64).reshape(m, n) ** 2).mean(axis=1))


FOLLOWS = 0.5                 # the envelope match from which a recording holds what was sent: 0.94 or more on the Field where it did, 0.42 or less where not


def envelope_lag(reference: np.ndarray, recorded: np.ndarray, sr: int, max_lag_s: float = 1.5) -> tuple[float, float]:
    """How many seconds a recording runs behind what was sent (mono, at one rate), found by laying their level envelopes over
    each other, and how well they match there (1 = the same shape)."""
    er, ec = (e - e.mean() if len(e) else e for e in (_level_steps(reference, sr), _level_steps(recorded, sr)))
    best, found, match = -1e9, 0, 0.0
    for lag in range(-int(max_lag_s * 100), int(max_lag_s * 100) + 1):     # above 0 the recording is late
        a, b = er[max(0, -lag):], ec[max(0, lag):]
        n = min(len(a), len(b))
        if n < 20:
            continue
        a, b = a[:n], b[:n]
        dot, loud = float((a * b).sum()), float(np.sqrt((b ** 2).sum())) + EPS
        v = dot / (float(np.sqrt((er ** 2).sum())) + EPS) / loud            # against all that was sent: a short overlap cannot win
        if v > best:
            best, found, match = v, lag, dot / (float(np.sqrt((a ** 2).sum())) + EPS) / loud
    return found / 100.0, match


def same_sound(a: np.ndarray, b: np.ndarray, sr: int, at: int, within_ms: float = 60.0) -> tuple[float | None, float | None]:
    """How much of one recording is found again in another (mono, at one rate) from its sample `at` on, 0 to 1, and how many ms
    later. It goes by quarter seconds, each laid where it fits best within `within_ms`, so a tape that wavers does no harm, and
    takes the median over those in which `a` sounds. (None, None) when it nowhere does."""
    n, w = sr // 4, int(within_ms / 1000 * sr)
    pieces = [(i, a[i: i + n]) for i in range(0, len(a) - n + 1, n)]
    loud = max((rms_db(p) for _, p in pieces), default=-240.0)
    found = []
    for i, piece in pieces:
        if loud < -90 or rms_db(piece) < loud - 30:
            continue
        first = max(0, at + i - w)          # also for the first piece: a tape plays a few ms early, and a short part has no other
        there = b[first: at + i + n + w]
        if len(there) < n:
            break
        energy = np.cumsum(np.concatenate([[0.0], there.astype(np.float64) ** 2]))
        fit = correlate(there, piece, mode="valid", method="fft") / (np.sqrt(np.sum(piece.astype(np.float64) ** 2) * (energy[n:] - energy[:-n])) + EPS)
        k = int(np.argmax(fit))
        found.append((float(fit[k]), (first + k - at - i) / sr * 1000.0))
    return tuple(float(np.median(v)) for v in zip(*found)) if found else (None, None)


def pause_drop_db(sent: np.ndarray, sent_sr: int, recorded: np.ndarray, rec_sr: int, lag_s: float) -> float | None:
    """How many dB quieter a recording, lag_s behind, is where the speech that was sent pauses. A vocoder falls silent with the
    voice: by 22 to 32 dB on the Field, whatever its settings. A synth that takes no notice of the voice plays on: 0.4 dB at most.
    None when nothing pauses. All mono, and only as long as the carrier is held."""
    said, heard = _level_steps(sent, sent_sr), _level_steps(recorded, rec_sr)
    late = int(round(lag_s * 100))
    heard = heard[late:] if late >= 0 else np.concatenate([np.zeros(-late), heard])
    n = min(len(said), len(heard))
    if n == 0 or said.max() <= 0:
        return None
    speaking = said[:n] > 0.05 * said.max()
    pausing = np.convolve(speaking, np.ones(21), "same")[:n] == 0       # 100 ms clear of any word, for the sound's own attack and release
    if not speaking.any() or pausing.sum() < 10:
        return None
    return 10.0 * float(np.log10((heard[:n][speaking] ** 2).mean() + EPS) - np.log10((heard[:n][pausing] ** 2).mean() + EPS))


def speech_intelligibility(reference: np.ndarray, ref_sr: int, recorded: np.ndarray, rec_sr: int, max_lag_s: float = 1.5) -> dict[str, Any]:
    """STOI (0-1) of a recording against the speech that was sent, after aligning the two by their level
    envelopes. Compares the overlap; repeatable to about 0.005 on the Field. STOI ignores content above
    about 5 kHz, so it undervalues consonants; it ranks vocoder settings well, Whisper does not."""
    from pystoi import stoi

    def mono16(x, sr):
        x = np.asarray(x, dtype=np.float64)
        return resample(x.mean(axis=1) if x.ndim == 2 else x, sr, 16000)
    ref = mono16(reference, ref_sr); rec = mono16(recorded, rec_sr)
    lag, match = envelope_lag(ref, rec, 16000, max_lag_s)
    shift = int(round(lag * 16000))
    rec = rec[shift:] if shift >= 0 else np.concatenate([np.zeros(-shift), rec])
    n = min(len(ref), len(rec))
    if n < 16000:
        return {"stoi": None, "lag_ms": None, "reason": "less than a second of overlap"}
    value = float(stoi(ref[:n], rec[:n], 16000, extended=False))
    return {"stoi": round(value, 3), "lag_ms": round(lag * 1000.0), "envelope_match": round(match, 2), "seconds_compared": round(n / 16000.0, 1)}


ONSET_WINDOW_MS = 80.0        # how far from its moment a note's onset is looked for, and what counts as "around" an onset


def onset_strength(x: np.ndarray, sr: int, hop: int = 256, nfft: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Spectral flux: how many dB the spectrum rises from one frame to the next, averaged over it. Peaks mark note starts,
    even inside another note's tail. Returns (times, strength)."""
    if len(x) < nfft + hop:
        return np.zeros(0), np.zeros(0)
    _, t, Z = stft(x.astype(np.float64), fs=sr, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
    mag = 20.0 * np.log10(np.abs(Z) + 1e-6)
    return t[1:], np.maximum(np.diff(mag, axis=1), 0.0).mean(axis=0)


def _is_onset(peak: float, around: np.ndarray) -> bool:
    """Whether a peak of the flux is a new sound: it lifts the whole spectrum, as a drum does even in the tail of another,
    or it stands far out from what the spectrum does within ONSET_WINDOW_MS, as a new tone does. Set on patterns rendered
    from the Field's own kits: it finds 94 % or more of the hits played and reports 95 % or more of those left out; in
    rolls faster than about 45 ms a hit it loses one in five."""
    return peak >= 4.0 or (peak >= 1.0 and peak >= 3.0 * float(np.median(around)))


def onset_times(x: np.ndarray, sr: int, min_gap_s: float = 0.03) -> list[float]:
    """Seconds at which something new starts, at least min_gap_s apart (the stronger of two closer ones wins)."""
    t, flux = onset_strength(x, sr)
    if len(flux) < 3:
        return []
    w = int(ONSET_WINDOW_MS / 1000.0 / float(t[1] - t[0]))
    found: list[int] = []
    for i in range(1, len(flux) - 1):
        if flux[i] < flux[i - 1] or flux[i] <= flux[i + 1] or not _is_onset(flux[i], flux[max(0, i - w): i + w + 1]):
            continue
        if found and t[i] - t[found[-1]] < min_gap_s:
            if flux[i] > flux[found[-1]]:
                found[-1] = i
            continue
        found.append(i)
    return [float(t[i]) for i in found]


def onset_offset_ms(x: np.ndarray, sr: int, expected: int, before_ms: float = ONSET_WINDOW_MS, after_ms: float = ONSET_WINDOW_MS) -> float | None:
    """Offset in ms between the strongest onset near `expected` (a sample index) and `expected` itself, None when nothing
    new starts there. A caller that knows of neighbouring notes narrows the window so as not to catch theirs."""
    w = int(ONSET_WINDOW_MS / 1000.0 * sr)
    a = max(0, expected - w - 2048)
    t, flux = onset_strength(x[a: expected + w + 2048], sr)
    offsets = (t - (expected - a) / sr) * 1000.0
    near = np.nonzero((offsets >= -before_ms) & (offsets <= after_ms))[0]
    if len(near) == 0:
        return None
    peak = near[int(np.argmax(flux[near]))]
    if not _is_onset(flux[peak], flux[np.abs(offsets) <= ONSET_WINDOW_MS]):
        return None
    # The frames that find it are 23 ms long and 6 ms apart, and see a sound that breaks a silence half a frame early. Within
    # 12 ms of it, frames of 6 ms every 0.7 ms place it: on 23 sounds of the Field 1 ms early in the middle, 3 ms off at most.
    at, reach = a + int(t[peak] * sr), int(0.012 * sr)
    from_ = max(0, at - reach - 128)
    t, flux = onset_strength(x[from_: at + reach + 128], sr, hop=32, nfft=256)
    return round((from_ - expected) / sr * 1000.0 + float(t[int(np.argmax(flux))]) * 1000.0, 1) if len(flux) else round(float(offsets[peak]), 1)


def harmonic_levels(x: np.ndarray, sr: int, f0: float, n_harm: int = 24, nperseg: int = 4096, hop: int = 512) -> tuple[np.ndarray, float]:
    """Level in dB of the first n_harm harmonics of f0 over time (rows = harmonics), and the hop in seconds."""
    from scipy.signal import stft

    f, _, Z = stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg - hop)
    S = 20 * np.log10(np.abs(Z) + 1e-9)
    rows = []
    for k in range(1, n_harm + 1):
        i = int(np.argmin(np.abs(f - f0 * k)))
        rows.append(S[max(0, i - 2): i + 3].max(axis=0))
    return np.array(rows), hop / sr


def modulation_rate(x: np.ndarray, sr: int, f0: float, lo_hz: float = 0.4, hi_hz: float = 40.0, n_harm: int = 24) -> dict[str, float | None]:
    """Rate of periodic spectral movement on a held note of pitch f0, from the harmonics' level series
    (a phaser, a filter LFO or a tremolo all show as periodic dips walking across harmonics).
    Returns the rate in Hz with its prominence over the modulation spectrum's median (None when nothing
    periodic stands out), and the median peak-to-peak swing of the harmonics in dB."""
    if x.ndim == 2:
        x = x.mean(axis=1)
    H, hop = harmonic_levels(x.astype(np.float64), sr, f0, n_harm=n_harm)
    if H.shape[1] < 16:
        return {"rate_hz": None, "prominence": 0.0, "swing_db": 0.0}
    H = H[:, 2:-2]
    n_ma = max(3, int(1.0 / hop) | 1)
    combined = None
    fr = None
    for k in range(H.shape[0]):
        s = H[k] - np.convolve(H[k], np.ones(n_ma) / n_ma, mode="same")
        s = s - s.mean()
        n = 1 << ((len(s) - 1).bit_length() + 2)
        spec = np.abs(np.fft.rfft(s * np.hanning(len(s)), n))
        fr = np.fft.rfftfreq(n, hop)
        band = (fr >= lo_hz) & (fr <= hi_hz)
        spec = spec / (np.median(spec[band]) + 1e-12)
        combined = spec if combined is None else combined + spec
    band = (fr >= lo_hz) & (fr <= hi_hz)
    i = int(np.argmax(combined[band]))
    prom = float(combined[band][i] / (np.median(combined[band]) + 1e-12))
    swing = float(np.median(np.percentile(H, 95, axis=1) - np.percentile(H, 5, axis=1)))
    return {"rate_hz": round(float(fr[band][i]), 2) if prom > 8 else None, "prominence": round(prom, 1), "swing_db": round(swing, 1)}
