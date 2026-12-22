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


def available_voices(language: str | None = None) -> list[dict[str, str]]:
    """The voices `say` offers, all of them or those of a language ("en") or a country's ("en_GB")."""
    try:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=20).stdout
    except Exception as e:
        raise RuntimeError(f"the macOS say command is not available: {e}")
    lines = [re.match(r"(.+?)\s+([a-z]{2,3}(?:_\w+)+)\s+#", line.strip()) for line in out.splitlines()]      # "Eddy (English (UK)) en_GB    # Hello! ..."
    wanted = (language or "").replace("-", "_").lower()
    return [{"name": m[1], "language": m[2]} for m in lines if m and (not wanted or f"{m[2]}_".lower().startswith(wanted + "_"))]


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
        cmd = ["say", "-o", path, "--file-format=WAVE", f"--data-format=LEI16@{RATE}"]
        if voice:
            cmd += ["-v", voice]
        if rate:
            cmd += ["-r", str(int(rate))]
        r = subprocess.run([*cmd, text], capture_output=True, text=True, timeout=120)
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
