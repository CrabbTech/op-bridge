"""Local speech for the Field's vocoder: macOS `say` synthesises text offline, the bridge streams the audio into the
Field over USB (the Field's input source set to usb audio) while playing carrier notes over MIDI."""
from __future__ import annotations

import functools
import os
import re
import subprocess
import tempfile
from typing import Any

import numpy as np
import soundfile as sf

RATE = 44100                # samples per second of everything spoken here
PATIENCE = 8.0              # seconds that say gets beside what a long text takes; it needs one or two


def available_voices(language: str | None = None) -> list[dict[str, str]]:
    """The voices `say` offers, all of them or those of a language ("en") or a country's ("en_GB")."""
    out = _say(["-v", "?"], PATIENCE).stdout
    lines = [re.match(r"(.+?)\s+([a-z]{2,3}(?:_\w+)+)\s+#", line.strip()) for line in out.splitlines()]      # "Eddy (English (UK)) en_GB    # Hello! ..."
    wanted = (language or "").replace("-", "_").lower()
    return [{"name": m[1], "language": m[2]} for m in lines if m and (not wanted or f"{m[2]}_".lower().startswith(wanted + "_"))]


def _say(args: list[str], seconds: float) -> subprocess.CompletedProcess:
    """Run `say`, which takes about a hundredth of the seconds it speaks for. When the Mac's list of audio devices changes meanwhile, as
    it does when an iPad nearby comes or goes, it never ends, though its file is written (60 of 60 times on 2026-12-22, and none
    of 72 without a change). So it is given `seconds`, and then a second one is asked, with more time."""
    for patience in (seconds, 4 * seconds):
        try:
            return subprocess.run(["say", *args], capture_output=True, text=True, timeout=patience)
        except subprocess.TimeoutExpired:
            continue
        except OSError as e:
            raise RuntimeError(f"the macOS say command is not available: {e}") from e
    raise RuntimeError("macOS's say did not come to an end, twice; try again in a moment")


@functools.lru_cache(maxsize=16)
def speak(text: str, voice: str | None = None, rate: int | None = None) -> np.ndarray:
    """A text read by the built-in speech engine, as 16-bit mono samples at RATE. What it said lately is kept, so a tool can
    find out how long the words take before it asks the human for anything, and then play the same ones."""
    if not text or not text.strip():
        raise ValueError("give some text to speak")
    voice = (voice or "").strip()
    names = {n.casefold() for v in available_voices() for n in (v["name"], v["name"].split(" (")[0])} if voice else set()
    if names and voice.casefold() not in names:
        raise ValueError(f"this Mac has no voice called {voice!r}, and say would use another one without a word; list_voices names them")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "speech.wav")
        args = ["-o", path, "--file-format=WAVE", f"--data-format=LEI16@{RATE}"]
        if voice:
            args += ["-v", voice]
        if rate:
            args += ["-r", str(int(rate))]
        r = _say([*args, text], PATIENCE + len(text) / 50)
        if r.returncode != 0 or not os.path.exists(path):
            raise RuntimeError(f"say failed: {r.stderr.strip() or r.stdout.strip() or 'no output'}; list_voices names the voices")
        x, _ = sf.read(path, dtype="int16")
    x.flags.writeable = False           # every caller gets the same array
    return x


def synthesize(text: str, out_path: str, voice: str | None = None, rate: int | None = None) -> dict[str, Any]:
    """Text -> 16-bit 44.1 kHz mono WAV with the built-in speech engine. Returns duration and peak."""
    x = speak(text, voice, rate)
    sf.write(out_path, x, RATE, subtype="PCM_16")
    peak = float(np.abs(x / 32768.0).max()) if len(x) else 0.0
    return {"path": out_path, "seconds": round(len(x) / RATE, 2), "samplerate": RATE, "peak_dbfs": round(20 * np.log10(peak + 1e-9), 1), "voice": voice or "default"}
