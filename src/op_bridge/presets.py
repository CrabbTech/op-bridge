"""Read and write OP-1 field preset files.

A preset is an AIFF-C file with an `APPL` chunk whose payload is the four bytes `op-1`
followed by JSON. The JSON holds the engine type, knob values, envelope, FX and LFO. The
sound data (`SSND`) is a short sample for synth engines and the sample bank for sampler and
drum kits. Values in the JSON are integers, mostly 0 to 32767, some bipolar.

Slots are files: in disk mode the Field mounts as a volume with `synth/user/1.aif` to
`8.aif` and `drum/user/1.aif` to `8.aif`. Writing a file there sets that slot.
"""
from __future__ import annotations

import filecmp
import json
import os
import re
import struct
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from .effects import EFFECTS
from .notes import DRUM_FIRST_NOTE, DRUM_KEYS, field_key_name
from .session import read_own_json, write_json

RAW_MAX = 32767

# Preset names as the Field writes them: the distinct names in the backups are at most 12 characters ("wobble pipes") and use
# only lowercase letters, digits, space, '-' and '#' ("baby string", "china whist", "2014-268#01", "de4d-mall").
PRESET_NAME_MAX = 12
NAME_DISALLOWED = re.compile(r"[^a-z0-9 \-#]+")


def normalize_preset_name(name: str) -> tuple[str, str | None]:
    """A preset name shaped like the ones the Field writes: lowercase, only [a-z0-9 -#], single spaces, at most
    PRESET_NAME_MAX characters. Returns (name, note); the note says what changed, None when nothing did.
    Raises ValueError when nothing usable is left."""
    if not isinstance(name, str):
        raise ValueError("name must be a string")
    cleaned = " ".join(NAME_DISALLOWED.sub(" ", name.lower()).split())
    cleaned = cleaned[:PRESET_NAME_MAX].rstrip()
    if not cleaned:
        raise ValueError(f"name {name!r} has no usable characters; the Field writes lowercase letters, digits, space, '-' and '#'")
    note = None if cleaned == name else (f"{name!r} -> {cleaned!r} (the Field writes at most {PRESET_NAME_MAX} characters: "
                                         "lowercase letters, digits, space, '-' and '#')")
    return cleaned, note

# Engines and what their four encoders do, blue to orange, from TE's user guide (pages 13 to 20, read from the page images:
# the extracted text interleaves the two columns of a page). "shift" is the page behind the shift key, blank where there is none.
SYNTH_ENGINES: dict[str, dict[str, list[str]]] = {
    "cluster": {"knobs": ["wave number", "wave envelope", "spread", "unitor"], "shift": ["", "", "", ""]},
    "digital": {"knobs": ["wave shaper", "octave", "detune and ring modulation", "digitalness"], "shift": ["", "", "", ""]},
    "dimension": {"knobs": ["waveform", "modulation", "filter cutoff frequency", "filter resonance"], "shift": ["", "", "", ""]},
    "dna": {"knobs": ["dna filter", "wave number", "wave modifier", "noise"], "shift": ["", "", "", ""]},
    "drwave": {"knobs": ["wave type and length", "filter", "phase", "chorus"], "shift": ["", "", "", ""]},
    "dsynth": {"knobs": ["env crossfader", "waveform", "envelope", "cross modulation"], "shift": ["frequency", "waveform", "envelope", "filter cutoff frequency"]},
    "fm": {"knobs": ["fm amount", "frequency", "topology", "detune"], "shift": ["", "", "", ""]},
    "phase": {"knobs": ["phase shift", "distortion amount", "phase filter", "phase tilt"], "shift": ["", "", "", ""]},
    "pulse": {"knobs": ["filter", "amplitude", "second pulse", "modulation"], "shift": ["", "", "", ""]},
    "string": {"knobs": ["tension", "decay", "detune", "impulse"], "shift": ["", "", "", ""]},
    "voltage": {"knobs": ["modulation", "ground noise", "phase filter", "detune"], "shift": ["", "", "", ""]},
    "vocoder": {"knobs": ["waveform", "formant", "bands", "mix"], "shift": ["", "", "", ""]},
    "amp": {"knobs": ["volume", "compressor", "tone", "overdrive"], "shift": ["", "", "", ""]},
    "sampler": {"knobs": ["start", "loop in", "loop out", "end"], "shift": ["direction", "fine tune", "loop fade", "gain"]},
}

# Effect types and their four encoders: the effects module holds the one table.
FX_TYPES: dict[str, list[str]] = {name: fx["knobs"] for name, fx in EFFECTS.items()}

LFO_TYPES: dict[str, list[str]] = {
    "random": ["speed", "amount", "destination", "envelope"],
    "element": ["source", "amount", "destination", "parameter"],
    "midi": ["parameter 1", "parameter 2", "parameter 3", "parameter 4"],
    "tremolo": ["speed", "pitch amount", "volume level", "pitch envelope"],
    "value": ["speed", "amount", "destination", "parameter"],
    "velocity": ["destination amount", "volume amount", "destination", "parameter"],
}
LFO_SHIFT: dict[str, list[str]] = {
    "midi": ["destination 1", "destination 2", "destination 3", "destination 4"],
    "tremolo": ["speed fine", "", "", "lfo shape"],
    "value": ["speed fine", "", "", ""],
}

ENVELOPE = ["attack", "decay", "sustain", "release"]
ENVELOPE_SHIFT = ["play mode", "portamento", "bend range", "volume"]

# Play mode is stored as an encoder position in four bins of 4096. TE's guide to the original OP-1 lists poly, mono, legato and
# unison in that order, and the Field's own presets agree: chord, organ and voice sounds hold 2048 or 4000, basses 5117 to 7167
# or 9216, one lead 14336. Each value below is one the Field wrote; that each plays as named has not been heard on the device.
PLAY_MODES = {"poly": 2048, "mono": 5120, "legato": 9216, "unison": 14336}


class Voice(BaseModel):
    """How a synth sound takes notes: the page behind shift on the envelope screen, which no MIDI message reaches."""
    model_config = ConfigDict(extra="forbid")
    play_mode: Literal["poly", "mono", "legato", "unison"] | None = None
    portamento: float | None = None
    bend_range: float | None = None
    volume: float | None = None


def pct_to_raw(x: float, bipolar: bool = False) -> int:
    """0..1 (or -1..1 when bipolar) -> integer the Field stores."""
    if bipolar:
        return int(round(max(-1.0, min(1.0, x)) * RAW_MAX))
    return int(round(max(0.0, min(1.0, x)) * RAW_MAX))


# --------------------------------------------------------------------------- file format

def _read_chunks(data: bytes) -> tuple[bytes, list[tuple[bytes, bytes]]]:
    """The form type and the chunks of an AIFF file. A file shorter than its own headers say raises: the Field plays such a
    preset as silence or noise, and its settings, which come before the audio, would still read back as correct."""
    if data[:4] != b"FORM" or len(data) < 12:
        raise ValueError("not an AIFF file")
    end = 8 + struct.unpack(">I", data[4:8])[0]
    if len(data) < end:
        raise ValueError(f"the file is cut short: {len(data)} of {end} bytes")
    pos = 12
    chunks: list[tuple[bytes, bytes]] = []
    while pos + 8 <= end:
        cid = data[pos:pos + 4]
        size = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        if pos + 8 + size > end:
            raise ValueError(f"the {cid.decode('ascii', 'replace')} chunk is cut short: {end - pos - 8} of {size} bytes")
        chunks.append((cid, data[pos + 8:pos + 8 + size]))
        pos += 8 + size + (size & 1)
    return data[8:12], chunks


def _write_chunks(form_type: bytes, chunks: list[tuple[bytes, bytes]]) -> bytes:
    body = bytearray(form_type)
    for cid, payload in chunks:
        body += cid + struct.pack(">I", len(payload)) + payload
        if len(payload) & 1:
            body += b"\x00"
    return b"FORM" + struct.pack(">I", len(body)) + bytes(body)


@dataclass
class PresetFile:
    form_type: bytes
    chunks: list[tuple[bytes, bytes]]
    meta: dict[str, Any]

    @property
    def kind(self) -> str:
        return "drum" if self.meta.get("type") in ("drum", "dbox") else "synth"

    @property
    def engine(self) -> str:
        return str(self.meta.get("type"))

    @property
    def name(self) -> str:
        return str(self.meta.get("name", ""))

    def summary(self) -> dict[str, Any]:
        m = self.meta
        out: dict[str, Any] = {"kind": self.kind, "engine": m.get("type"), "name": m.get("name"), "octave": m.get("octave"),
                               "fx": {"type": m.get("fx_type"), "active": m.get("fx_active"), "params": m.get("fx_params", [])[:4]},
                               "lfo": {"type": m.get("lfo_type"), "active": m.get("lfo_active"), "params": m.get("lfo_params", [])[:4]}}
        if self.kind == "synth":
            out["knobs"] = m.get("knobs", [])[:4]
            out["knobs_shift"] = m.get("knobs", [])[4:8]
            out["adsr"] = m.get("adsr", [])[:4]
            out["adsr_shift"] = m.get("adsr", [])[4:8]
        else:
            out["drum_envelope"] = m.get("dyna_env", [])[:4]
            out["keys"] = 24 if "dbox_data" in m or "start" in m else None
            out["first_key"] = f"{drum_key_name(0)} (MIDI {DRUM_FIRST_NOTE})"
            if m.get("type") == "drum" and "start" in m and "end" in m:
                ch, frames, _ = comm_fields(self)
                out["bank_seconds"] = round(frames / DRUM_SAMPLERATE, 3) if frames else None
                out["keys_used"] = sum(1 for s, e in zip(m["start"], m["end"]) if e > s)
                out["play_modes"] = sorted(set(m.get("playmode", [])))
                out["stacked_ab"] = any(m.get("pan_ab", []))
        return out


def read_preset(path: str) -> PresetFile:
    with open(path, "rb") as f:
        data = f.read()
    form_type, chunks = _read_chunks(data)
    meta = None
    for cid, payload in chunks:
        if cid == b"APPL" and payload[:4] == b"op-1":
            meta = json.loads(payload[4:].decode("utf-8").rstrip("\x00"))
    if meta is None:
        raise ValueError(f"{path}: no op-1 metadata chunk")
    return PresetFile(form_type=form_type, chunks=chunks, meta=meta)


def write_preset(path: str, preset: PresetFile) -> str:
    payload = b"op-1" + json.dumps(preset.meta, separators=(",", ":"), sort_keys=True).encode("utf-8") + b"\n"
    if len(payload) & 1:
        payload += b" "
    new_chunks = []
    replaced = False
    for cid, body in preset.chunks:
        if cid == b"APPL" and body[:4] == b"op-1":
            new_chunks.append((cid, payload)); replaced = True
        else:
            new_chunks.append((cid, body))
    if not replaced:
        # put it before SSND, like the Field does
        idx = next((i for i, (cid, _) in enumerate(new_chunks) if cid == b"SSND"), len(new_chunks))
        new_chunks.insert(idx, (b"APPL", payload))
    data = _write_chunks(preset.form_type, new_chunks)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------- authoring

def make_synth_preset(template: PresetFile, engine: str, name: str, knobs: list[float] | None = None, knobs_shift: list[float] | None = None,
                      adsr: list[float] | None = None, fx: str | None = None, fx_params: list[float] | None = None, fx_active: bool = True,
                      lfo: str | None = None, lfo_params: list[float] | None = None, lfo_active: bool = True, octave: int = 0) -> PresetFile:
    """Build a synth preset from a template file's audio, replacing the metadata.

    All parameter lists are 0..1 fractions of the encoder range (bipolar ones may be -1..1).
    Missing lists keep the template's values.
    """
    if engine not in SYNTH_ENGINES:
        raise ValueError(f"unknown engine {engine!r}; known: {sorted(SYNTH_ENGINES)}")
    if fx is not None and fx not in FX_TYPES:
        raise ValueError(f"unknown fx {fx!r}; known: {sorted(FX_TYPES)}")
    if lfo is not None and lfo not in LFO_TYPES:
        raise ValueError(f"unknown lfo {lfo!r}; known: {sorted(LFO_TYPES)}")
    meta = dict(template.meta)
    for k in ("base_freq", "fade", "stereo", "original_folder"):
        meta.pop(k, None)
    meta["type"] = engine
    meta["name"], _ = normalize_preset_name(name)
    meta["octave"] = int(max(-4, min(4, octave)))
    meta["synth_version"] = 3
    meta["mtime"] = float(int(time.time()))
    knob_raw = list(meta.get("knobs", [0] * 8))[:8] + [0] * (8 - len(meta.get("knobs", [])))
    if knobs is not None:
        for i, v in enumerate(knobs[:4]):
            knob_raw[i] = pct_to_raw(v, bipolar=v < 0)
    if knobs_shift is not None:
        for i, v in enumerate(knobs_shift[:4]):
            knob_raw[4 + i] = pct_to_raw(v, bipolar=v < 0)
    meta["knobs"] = knob_raw
    adsr_raw = list(meta.get("adsr", [0] * 8))[:8] + [0] * (8 - len(meta.get("adsr", [])))
    if adsr is not None:
        for i, v in enumerate(adsr[:4]):
            adsr_raw[i] = pct_to_raw(v)
    meta["adsr"] = adsr_raw
    if fx is not None:
        meta["fx_type"] = fx
    meta["fx_active"] = bool(fx_active)
    fx_raw = list(meta.get("fx_params", [0] * 8))[:8] + [0] * (8 - len(meta.get("fx_params", [])))
    if fx_params is not None:
        for i, v in enumerate(fx_params[:4]):
            fx_raw[i] = pct_to_raw(v, bipolar=v < 0)
    meta["fx_params"] = fx_raw
    if lfo is not None:
        meta["lfo_type"] = lfo
    meta["lfo_active"] = bool(lfo_active)
    lfo_raw = list(meta.get("lfo_params", [0] * 8))[:8] + [0] * (8 - len(meta.get("lfo_params", [])))
    if lfo_params is not None:
        for i, v in enumerate(lfo_params[:4]):
            lfo_raw[i] = pct_to_raw(v, bipolar=v < 0)
    meta["lfo_params"] = lfo_raw
    return PresetFile(form_type=template.form_type, chunks=list(template.chunks), meta=meta)


def find_field_volume() -> str | None:
    """The mounted OP-1 disk, when the Field is in disk mode."""
    for name in ("OP-1", "OP-1 field", "OP1"):
        p = os.path.join("/Volumes", name)
        if os.path.isdir(os.path.join(p, "synth")) and os.path.isdir(os.path.join(p, "drum")):
            return p
    return None


def slot_path(volume: str, kind: str, slot: int) -> str:
    if kind not in ("synth", "drum") or not 1 <= slot <= 8:
        raise ValueError("kind must be synth or drum and slot 1-8")
    return os.path.join(volume, kind, "user", f"{slot}.aif")


# --------------------------------------------------------------------------- templates

COMPRESSION_NAME = b"Signed integer (little-endian) linear PCM"


def comm_chunk(channels: int, frames: int, samplerate: int) -> bytes:
    """AIFC COMM chunk byte for byte like the Field writes it (64 bytes for the name TE uses)."""
    return struct.pack(">hIh", channels, frames, 16) + _ieee754_extended(samplerate) + b"sowt" + bytes([len(COMPRESSION_NAME)]) + COMPRESSION_NAME


def silent_template(seconds: float = 1.0, samplerate: int = 44100) -> PresetFile:
    """A synth preset skeleton with a short quiet mono sample, mirroring the chunk layout the Field writes."""
    import numpy as np
    frames = 44160 if seconds == 1.0 and samplerate == 44100 else int(seconds * samplerate)
    fver = struct.pack(">I", 0xA2805140)
    comm = comm_chunk(1, frames, samplerate)
    t = np.arange(frames) / samplerate
    wave = (0.2 * np.sin(2 * np.pi * 220.0 * t) * np.exp(-3.0 * t)).astype(np.float32)
    ssnd = struct.pack(">II", 0, 0) + (wave * 32767).astype("<i2").tobytes()
    meta = {"adsr": [64, 10746, 32767, 4000, 4000, 64, 4000, 18021], "fx_active": False, "fx_params": [8000] * 4 + [0] * 4, "fx_type": "delay",
            "knobs": [16384] * 4 + [0] * 4, "lfo_active": False, "lfo_params": [8000] * 4 + [0] * 4, "lfo_type": "tremolo",
            "name": "template", "octave": 0, "synth_version": 3, "type": "cluster"}
    return PresetFile(form_type=b"AIFC", chunks=[(b"FVER", fver), (b"COMM", comm), (b"SSND", ssnd)], meta=meta)


def _ieee754_extended(x: float) -> bytes:
    """80-bit IEEE 754 extended float, as AIFF sample rates are stored."""
    import math
    if x == 0:
        return b"\x00" * 10
    sign = 0
    if x < 0:
        sign = 0x8000; x = -x
    m, e = math.frexp(x)
    exp = e + 16382
    mant = int(m * (1 << 64))
    return struct.pack(">H", sign | exp) + struct.pack(">Q", mant)


# --------------------------------------------------------------------------- drum sampler specification
#
# Learned from the seven `drum` kits and the one `dbox` kit the Field wrote (field-backup/*/drum/user,
# 2026-09-26). Every drum kit is a stereo 16-bit 44.1 kHz bank (the longest factory kit is 19.66 s) with
# 24 per-key arrays, one entry per key from MIDI 53 (the Field's F2) upward: start, end, pitch, playmode, reverse,
# volume, pan, pan_ab, attack, fademode. dyna_env[8] is the drum envelope (attack, gain, release, timing,
# then four unused zeros); fx and lfo blocks are the same as for synths. dbox kits replace the per-key
# arrays with dbox_data[24][8] and carry a 22.05 kHz mono placeholder sample.
#
# Positions: start and end count units where 2^31 is the 20 second bank, so unit = 2^31 / 882000 per
# frame. TE's own values are exactly floor(frame * 2^31 / 882000) for integer frames (335 of 336 values
# in the backups; the one exception is a hand-nudged in point). Region boundaries checked against the
# audio fall in the silent 16-frame gaps between hits, and each bank ends 18 frames after the last end.
DRUM_BANK_SECONDS = 20.0
DRUM_SAMPLERATE = 44100
DRUM_BANK_FRAMES = int(DRUM_BANK_SECONDS * DRUM_SAMPLERATE)   # 882000
DRUM_POSITION_SPAN = 1 << 31                                   # positions are 0 .. 2^31-1 = 0 .. 20 s
DRUM_POSITION_UNIT = DRUM_POSITION_SPAN / DRUM_BANK_FRAMES     # about 2434.79 units per frame
DRUM_KEY_ARRAYS = ("start", "end", "pitch", "playmode", "reverse", "volume", "pan", "pan_ab", "attack", "fademode")
# play mode (orange encoder): a selector stored as the centre of an 8192-wide bin. TE's kits use 12288 on
# nearly every key and 20480 on the C#3/D#3 hi-hat keys (MIDI 61, 63) of every kit; 4096 appears once. Which mode each
# value plays (one shot, while held, loop) is not visible in the files: verify on the device.
DRUM_PLAYMODE_VALUES = (4096, 12288, 20480)
DRUM_PLAYMODE_DEFAULT = 12288
DRUM_PLAYMODE_HIHAT = 20480
DRUM_DIRECTION_FORWARD = 8192      # `reverse` array; every factory key is forward (one key holds 15353, still below 16384)
DRUM_PAN_CENTRE = 16384            # `pan`: 0 = left (or channel A when stacked) .. 32766 = right (channel B), 1024 per encoder step
DRUM_PAN_MAX = 32766
DRUM_GAIN_UNITY = 8192             # `volume` and dyna_env[1]: 8192 is the factory default; observed 3564 .. 15077 on keys
DRUM_ENVELOPE = ["attack", "gain", "release", "timing"]
DRUM_ENVELOPE_DEFAULT = [0, 8192, 0, 0, 0, 0, 0, 0]
DBOX_PARAMS = ["pitch", "waveform", "envelope", "cross modulation", "pitch 2", "waveform 2", "envelope 2", "filter cutoff"]


def drum_frame_to_position(frame: int, samplerate: int = DRUM_SAMPLERATE) -> int:
    """Sample frame -> start/end value, the exact integer arithmetic that reproduces TE's files."""
    return (int(frame) * DRUM_POSITION_SPAN) // int(DRUM_BANK_SECONDS * samplerate)


def drum_position_to_frame(value: int, samplerate: int = DRUM_SAMPLERATE) -> float:
    """start/end value -> sample frame (fractional; TE's values sit just below an integer frame)."""
    return value * DRUM_BANK_SECONDS * samplerate / DRUM_POSITION_SPAN


def drum_key_note(index: int) -> int:
    return DRUM_FIRST_NOTE + index


def drum_key_name(index: int) -> str:
    """The Field's name for a kit's key: 0 is F2, 23 is E4."""
    return field_key_name(drum_key_note(index))


def comm_fields(preset: PresetFile) -> tuple[int, int, int]:
    """(channels, frames, bits) from the COMM chunk; zeros when there is none."""
    for cid, body in preset.chunks:
        if cid == b"COMM" and len(body) >= 8:
            ch, frames, bits = struct.unpack(">hIh", body[:8])
            return ch, frames, bits
    return 0, 0, 0


def drum_kit_regions(preset: PresetFile) -> list[dict[str, Any]]:
    """Decode a `drum` kit's 24 keys into frames and seconds plus the per-key settings, key 0 = MIDI 53 (the Field's F2)."""
    m = preset.meta
    if m.get("type") != "drum":
        raise ValueError(f"not a drum sampler kit (type {m.get('type')!r})")
    out = []
    for i in range(DRUM_KEYS):
        s, e = m["start"][i], m["end"][i]
        sf_, ef_ = drum_position_to_frame(s), drum_position_to_frame(e)
        out.append({
            "key": i, "note": drum_key_note(i), "name": drum_key_name(i),
            "start": s, "end": e, "start_frame": round(sf_), "end_frame": round(ef_),
            "seconds": round((ef_ - sf_) / DRUM_SAMPLERATE, 4),
            "playmode": m["playmode"][i], "reverse": m["reverse"][i], "pitch": m["pitch"][i],
            "volume": m["volume"][i], "pan": m["pan"][i], "stacked_ab": bool(m["pan_ab"][i]),
            "attack": m["attack"][i], "fademode": m["fademode"][i],
        })
    return out


def check_synth(preset: PresetFile) -> list[str]:
    """Problems that would make a synth preset of any engine unlike anything the Field writes; empty when there are none."""
    m, problems = preset.meta, []
    if comm_fields(preset)[2] != 16:
        problems.append(f"COMM bits {comm_fields(preset)[2]}, the Field writes 16")
    if m.get("synth_version") != 3:
        problems.append(f"synth_version {m.get('synth_version')!r}, the Field writes 3")
    name = m.get("name")
    if not isinstance(name, str) or not name:
        problems.append("name must be a non-empty string")
    elif len(name) > PRESET_NAME_MAX:
        problems.append(f"name {name!r} is longer than {PRESET_NAME_MAX} characters, the longest the Field has written")
    elif NAME_DISALLOWED.search(name):
        problems.append(f"name {name!r} uses characters the Field has never written (only lowercase letters, digits, space, '-' and '#')")
    if not (isinstance(m.get("octave"), int) and -4 <= m["octave"] <= 4):
        problems.append(f"octave {m.get('octave')!r} outside -4..4")
    for key, lowest in (("knobs", -RAW_MAX), ("adsr", 0), ("fx_params", -RAW_MAX), ("lfo_params", -RAW_MAX)):
        values = m.get(key)
        if not (isinstance(values, list) and len(values) == 8 and all(isinstance(v, int) and not isinstance(v, bool) and lowest <= v <= RAW_MAX for v in values)):
            problems.append(f"{key} must be 8 integers from {lowest} to {RAW_MAX}")
    for block, types in (("fx", FX_TYPES), ("lfo", LFO_TYPES)):
        if m.get(f"{block}_type") not in types:
            problems.append(f"{block}_type {m.get(f'{block}_type')!r} unknown; known: {sorted(types)}")
        if m.get(f"{block}_active") not in (True, False):
            problems.append(f"{block}_active must be a boolean")
    return problems


def check_drum_kit(preset: PresetFile) -> list[str]:
    """Problems that would make a drum kit unlike anything the Field writes; empty when it matches the spec."""
    m = preset.meta
    problems: list[str] = []
    kind = m.get("type")
    if kind not in ("drum", "dbox"):
        return [f"type {kind!r} is not drum or dbox"]
    ch, frames, bits = comm_fields(preset)
    if bits != 16:
        problems.append(f"COMM bits {bits}, the Field writes 16")
    if m.get("drum_version") != 2:
        problems.append(f"drum_version {m.get('drum_version')!r}, the Field writes 2")
    env = m.get("dyna_env")
    if not (isinstance(env, list) and len(env) == 8 and all(isinstance(v, int) and 0 <= v <= RAW_MAX for v in env)):
        problems.append("dyna_env must be 8 integers 0..32767 (attack, gain, release, timing, 0, 0, 0, 0)")
    for block in ("fx_params", "lfo_params"):
        if not (isinstance(m.get(block), list) and len(m[block]) == 8):
            problems.append(f"{block} must hold 8 integers")
    if kind == "dbox":
        d = m.get("dbox_data")
        if not (isinstance(d, list) and len(d) == DRUM_KEYS and all(isinstance(r, list) and len(r) == 8 for r in d)):
            problems.append("dbox_data must be 24 keys of 8 integers")
        return problems
    if ch != 2:
        problems.append(f"COMM channels {ch}, drum kits are stereo")
    for arr in DRUM_KEY_ARRAYS:
        if not (isinstance(m.get(arr), list) and len(m[arr]) == DRUM_KEYS):
            problems.append(f"{arr} must have {DRUM_KEYS} entries")
    if problems:
        return problems
    for i in range(DRUM_KEYS):
        s, e = m["start"][i], m["end"][i]
        if not (0 <= s <= e < DRUM_POSITION_SPAN):
            problems.append(f"key {i} ({drum_key_name(i)}): start {s} and end {e} must satisfy 0 <= start <= end < 2^31")
        elif frames and drum_position_to_frame(e) > frames + 1:
            problems.append(f"key {i} ({drum_key_name(i)}): end is frame {drum_position_to_frame(e):.0f} but the bank holds {frames} frames")
        if m["playmode"][i] not in DRUM_PLAYMODE_VALUES:
            problems.append(f"key {i}: playmode {m['playmode'][i]} not one of {DRUM_PLAYMODE_VALUES}")
        if not 0 <= m["reverse"][i] <= RAW_MAX:
            problems.append(f"key {i}: reverse {m['reverse'][i]} outside 0..32767")
        if not 0 <= m["pan"][i] <= RAW_MAX:
            problems.append(f"key {i}: pan {m['pan'][i]} outside 0..32767")
        if not 0 <= m["volume"][i] <= RAW_MAX:
            problems.append(f"key {i}: volume {m['volume'][i]} outside 0..32767")
        if not isinstance(m["pan_ab"][i], bool):
            problems.append(f"key {i}: pan_ab must be a boolean")
        if not -RAW_MAX <= m["pitch"][i] <= RAW_MAX:
            problems.append(f"key {i}: pitch {m['pitch'][i]} outside -32767..32767")
    if frames > DRUM_BANK_FRAMES:
        problems.append(f"bank holds {frames} frames, more than the 20 s ({DRUM_BANK_FRAMES}) a position can address")
    return problems


# --------------------------------------------------------------------------- staging and install

def staging_dir(home: str) -> str:
    d = os.path.join(home, "staging")
    for k in ("synth", "drum"):
        os.makedirs(os.path.join(d, k), exist_ok=True)
    return d


def stage_preset(home: str, kind: str, slot: int, preset: PresetFile) -> str:
    if kind not in ("synth", "drum") or not 1 <= slot <= 8:
        raise ValueError("kind must be synth or drum and slot 1-8")
    return write_preset(os.path.join(staging_dir(home), kind, f"{slot}.aif"), preset)


def staged_presets(home: str) -> list[dict[str, Any]]:
    """The staged files as {kind, slot, path, engine, name}; one that cannot be read has an error in place of the last two."""
    out = []
    d = staging_dir(home)
    for kind in ("synth", "drum"):
        for f in sorted(os.listdir(os.path.join(d, kind))):
            if re.fullmatch(r"[1-8]\.aif", f):          # anything else in there is not ours to install
                entry: dict[str, Any] = {"kind": kind, "slot": int(f[0]), "path": os.path.join(d, kind, f)}
                try:
                    p = read_preset(entry["path"])
                    entry.update(engine=p.engine, name=p.name)
                except ValueError as e:
                    entry["error"] = str(e)
                out.append(entry)
    return out


def install_staged(home: str, volume: str, backup_dir: str | None = None, record_dir: str | None = None) -> dict[str, Any]:
    """Copy staged presets onto the mounted Field disk, backing up what they replace.

    Each file is written under a temporary name and compared with the staged one byte for byte, then renamed into place and
    compared again before the staged copy is removed. So a copy that was cut short never reaches a slot, and an eject in the
    middle loses nothing. Failures are reported per slot, not raised. With record_dir, a copy of each installed file is kept
    at record_dir/<kind>/user/<slot>.aif, the layout of a disk copy, so the newest local record of a slot is the file now on
    the Field rather than the one it replaced."""
    import shutil
    installed, backed_up, failed = [], [], []

    def same(src: str, copy: str) -> None:
        if not filecmp.cmp(src, copy, shallow=False):
            raise IOError(f"the copy on the Field differs from the staged file ({os.path.getsize(copy)} of {os.path.getsize(src)} bytes)")

    for entry in staged_presets(home):
        kind, slot, src = entry["kind"], entry["slot"], entry["path"]
        dst = slot_path(volume, kind, slot)
        tmp = dst + ".part"
        try:
            if entry.get("error"):
                raise ValueError(entry["error"])
            if backup_dir and os.path.exists(dst):
                bdir = os.path.join(backup_dir, kind)
                os.makedirs(bdir, exist_ok=True)
                shutil.copyfile(dst, os.path.join(bdir, f"{slot}.aif")); backed_up.append(dst)
            with open(src, "rb") as fi, open(tmp, "wb") as fo:
                shutil.copyfileobj(fi, fo, 1 << 20)
                fo.flush(); os.fsync(fo.fileno())
            same(src, tmp)
            os.replace(tmp, dst)
            same(src, dst)
            for junk in (f"._{slot}.aif", f"._{slot}.aif.part"):    # macOS leaves these beside files on a FAT disk
                junk = os.path.join(os.path.dirname(dst), junk)
                if os.path.exists(junk):
                    os.remove(junk)
            installed.append({"kind": kind, "slot": slot, "path": dst, "engine": entry["engine"], "name": entry["name"]})
            if record_dir:
                rdir = os.path.join(record_dir, kind, "user")
                os.makedirs(rdir, exist_ok=True)
                shutil.copyfile(src, os.path.join(rdir, f"{slot}.aif"))
            os.remove(src)
        except Exception as e:  # keep the staged file for a retry
            failed.append({"kind": kind, "slot": slot, "error": f"{type(e).__name__}: {e}"})
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass
    return {"installed": installed, "backed_up": backed_up, "failed": failed}


def eject_volume(volume: str) -> bool:
    import subprocess
    r = subprocess.run(["diskutil", "eject", volume], capture_output=True, text=True)
    return r.returncode == 0


# --------------------------------------------------------------------------- learning from the device

def backup_dirs(home: str, installed: bool = False) -> list[str]:
    """The copies of the Field's files on this computer, oldest first: "-disk" folders hold a whole disk, "-replaced" folders the
    slots one install overwrote. "-installed" folders come only when asked for, because the bridge wrote what they hold."""
    root = os.path.join(home, "field-backup")
    if not os.path.isdir(root):
        return []
    dirs = [os.path.join(root, d) for d in sorted(os.listdir(root)) if installed or not d.endswith("-installed")]
    return [d for d in dirs if os.path.isdir(d)]


def preset_paths(folder: str, kinds: Sequence[str] = ("synth", "drum")) -> Iterator[str]:
    """The preset files in one copy: slots under <kind>/user, the Field's own saves under synth/snapshot, and the flat <kind>
    layout of a "-replaced" folder."""
    for sub in (s for k in kinds for s in ((f"{k}/user", f"{k}/snapshot", k))):
        d = os.path.join(folder, sub)
        if os.path.isdir(d):
            yield from (os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith((".aif", ".aiff", ".aifc")) and not f.startswith("."))


def read_catalog(catalog_path: str) -> dict[str, dict[str, Any]]:
    """What learn_engines has collected: {"synth" | "drum" | "fx" | "lfo": {type: {"examples": [...]}}}."""
    return {"synth": {}, "drum": {}, "fx": {}, "lfo": {}, **read_own_json(catalog_path)}


def learn_engines(sources: str | Sequence[str], catalog_path: str) -> dict[str, Any]:
    """Read every preset under `sources` (copies of the Field's disk) and record, per engine, effect and LFO type, each set of
    values the Field has written. That is how the bridge learns the Field's real type strings and how far each encoder may go,
    so every distinct set is kept. Merges into the JSON catalog at `catalog_path`."""
    catalog = read_catalog(catalog_path)
    seen, new, unreadable = 0, 0, []

    def keep(section: str, key: str, example: dict[str, Any], *values: str) -> int:
        """Add an example unless one with the same values is there; the same values seen switched on count as switched on."""
        examples = catalog[section].setdefault(key, {"examples": []})["examples"]
        for old in examples:
            if all(old.get(v) == example.get(v) for v in values):
                if "active" in example:
                    old["active"] = bool(old.get("active") or example["active"])
                return 0
        examples.append(example)
        return 1

    for folder in [sources] if isinstance(sources, str) else sources:
        for path in preset_paths(folder):
            try:
                p = read_preset(path)
            except (ValueError, OSError) as e:
                unreadable.append(f"{path}: {e}")
                continue
            seen += 1
            m, file = p.meta, os.path.relpath(path, folder)
            if p.kind == "synth":
                new += keep("synth", p.engine, {"name": p.name, "file": file, "knobs": m.get("knobs"), "adsr": m.get("adsr"), "octave": m.get("octave")},
                            "knobs", "adsr", "octave")
            else:
                new += keep("drum", p.engine, {"name": p.name, "file": file, "dyna_env": m.get("dyna_env")}, "name", "dyna_env")
            for block in ("fx", "lfo"):
                if m.get(f"{block}_type"):
                    new += keep(block, m[f"{block}_type"], {"params": m.get(f"{block}_params"), "from": p.name, "active": bool(m.get(f"{block}_active"))}, "params")
    os.makedirs(os.path.dirname(catalog_path), exist_ok=True)
    write_json(catalog_path, catalog)
    out = {"presets_read": seen, "new_examples": new, "synth_engines": sorted(catalog["synth"]), "drum_engines": sorted(catalog["drum"]),
           "fx": sorted(catalog["fx"]), "lfo": sorted(catalog["lfo"]), "catalog": catalog_path}
    if unreadable:
        out["unreadable"] = unreadable
    return out


def known_engine_ids(catalog_path: str) -> dict[str, list[str]]:
    c = read_catalog(catalog_path)
    return {k: sorted(c[k]) for k in ("synth", "drum", "fx", "lfo")}


def copy_volume(src: str, dst: str) -> int:
    """Copy every preset file from a mounted Field disk (FAT, with flags copytree cannot set). Returns the file count."""
    import shutil
    n = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        rel = os.path.relpath(root, src)
        out = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(out, exist_ok=True)
        for f in files:
            if f.startswith("."):
                continue
            shutil.copyfile(os.path.join(root, f), os.path.join(out, f)); n += 1
    return n


def factory_example(home: str, engine: str, name: str | None = None) -> str | None:
    """A file from the backups to author a preset of this engine from: the newest one called `name`, otherwise a factory preset.

    The Field marks a factory preset with the folder it came from (original_folder); a file with "snapshot" there, or without
    the marker, is something a person or the bridge saved. The oldest of them is the one nobody has changed since."""
    best = None
    for folder in backup_dirs(home):
        for path in preset_paths(folder, ("synth",)):
            try:
                pf = read_preset(path)
            except (ValueError, OSError):
                continue
            if pf.engine != engine:
                continue
            if name is not None:
                best = ((), path) if pf.name == name else best
                continue
            factory = pf.meta.get("original_folder") not in (None, "snapshot")
            rank = (not factory, float(pf.meta.get("mtime") or 0.0), pf.name.isdigit())
            if best is None or rank < best[0]:
                best = (rank, path)
    return best[1] if best else None


# --------------------------------------------------------------------------- authoring from Field-written values

def catalog_examples(catalog_path: str, section: str, key: str) -> list[dict[str, Any]]:
    return read_catalog(catalog_path)[section].get(key, {}).get("examples", [])


def value_ranges(rows: Sequence[Sequence[int] | None]) -> list[tuple[int, int]] | None:
    """The lowest and highest value per position over the rows; None when there are none."""
    rows = [r for r in rows if r]
    return [(min(c), max(c)) for c in zip(*rows)] if rows else None


def place(values: list[int], fractions: Sequence[float | None], ranges: Sequence[tuple[int, int]] | None) -> tuple[list[int], list[int]]:
    """Put each fraction (0..1, None = leave alone) where it falls within the range the Field's files show for that encoder. One
    they show a single value for keeps the value it has. Returns the encoders that were set and those that were not, from 1."""
    done, kept = [], []
    for i, fraction in enumerate(list(fractions)[:len(values)]):
        lo, hi = ranges[i] if ranges and i < len(ranges) else (0, 0)
        if fraction is None:
            continue
        if hi > lo:
            values[i] = int(round(lo + (hi - lo) * max(0.0, min(1.0, float(fraction))))); done.append(i + 1)
        else:
            kept.append(i + 1)
    return done, kept


def _amount_encoders(lfo: str) -> list[int]:
    """The encoders that decide whether an LFO moves anything, from 0."""
    return [i for i, label in enumerate(LFO_TYPES.get(lfo, [])) if "amount" in label or "level" in label] or list(range(4))


def _is_shaped(block: str, kind: str, params: Sequence[int]) -> bool:
    """False for a block nobody has set up: an effect with every encoder on one value (the Field's import default is 8000
    throughout), or an LFO with its amounts at zero, which moves nothing."""
    first = list(params or [])[:4]
    return len(set(first)) > 1 if block == "fx" else any(first[i] for i in _amount_encoders(kind) if i < len(first))


def set_block(meta: dict[str, Any], catalog_path: str, block: Literal["fx", "lfo"], kind: str | None, active: bool | None,
              knobs: Sequence[float | None] | None, notes: dict[str, Any]) -> None:
    """The effect or LFO of a preset, from values the Field has written.

    A named type that the preset already has keeps the preset's values if they are set to something; otherwise the values come
    from an example of that type, by preference one that somebody set up and left switched on. `knobs` are fractions per
    encoder within the range the examples show. It is on or off as `active` says; without it, on when a type is named and
    otherwise as the preset had it."""
    types, name = (FX_TYPES, "effect") if block == "fx" else (LFO_TYPES, "LFO")
    params = (list(meta.get(f"{block}_params") or []) + [0] * 8)[:8]
    if kind is not None:
        if kind not in types:
            raise ValueError(f"unknown {name} {kind!r}; known: {sorted(types)}")
        has = meta.get(f"{block}_type") == kind
        if not (has and _is_shaped(block, kind, params)):
            examples = catalog_examples(catalog_path, block, kind)
            if examples:
                best = max(enumerate(examples), key=lambda e: (_is_shaped(block, kind, e[1]["params"]), bool(e[1].get("active")), e[0]))[1]
                params = (list(best["params"]) + [0] * 8)[:8]
                notes[f"{block}_from"] = best["from"]
            elif not has:
                raise ValueError(f"no file from this Field uses the {name} {kind!r}, so its values are not known; seen so far: "
                                 f"{known_engine_ids(catalog_path)[block]}. Ask the human to load a preset that uses it into a slot, enter disk mode, and call learn_engines.")
        meta[f"{block}_type"] = kind
    if knobs is not None:
        examples = catalog_examples(catalog_path, block, str(meta.get(f"{block}_type")))
        done, kept = place(params, list(knobs)[:4], value_ranges([params, *(e.get("params") for e in examples)]))
        notes[f"{block}_knobs_set"] = done
        if kept:
            notes[f"{block}_knobs_kept"] = kept
    meta[f"{block}_params"] = [int(v) for v in params]
    meta[f"{block}_active"] = bool(active) if active is not None else (kind is not None or bool(meta.get(f"{block}_active")))
    if block == "lfo" and meta["lfo_active"] and not _is_shaped("lfo", str(meta.get("lfo_type")), params):
        names = [f"lfo{i + 1} ({LFO_TYPES[meta['lfo_type']][i]})" for i in _amount_encoders(meta["lfo_type"])] if meta.get("lfo_type") in LFO_TYPES else ["lfo2"]
        notes["lfo_hint"] = f"this LFO moves nothing yet: raise {' or '.join(names)} with set_parameters after loading, or with lfo_knobs here"


# Ranges over every synth preset in the 2026-09 backups, for a computer without a catalog. The envelope page is the same for
# every engine.
ENVELOPE_RANGES = [(64, 7232), (2624, 16320), (0, 32767), (919, 16320), (2048, 14336), (64, 7712), (2048, 18432), (4000, 31589)]


def set_octave(meta: dict[str, Any], octave: int, notes: dict[str, Any]) -> None:
    """The octave a preset is shifted by, -4 to 4. The Field's own files hold -2 to 2; what goes beyond is noted."""
    meta["octave"] = max(-4, min(4, int(octave)))
    if meta["octave"] != octave:
        notes["octave_limited"] = f"{octave} -> {meta['octave']}: a preset shifts by 4 octaves at most"
    if abs(meta["octave"]) > 2:
        notes.setdefault("unverified", []).append(f"octave {meta['octave']}: the Field's own files hold -2 to 2")


def set_envelope(meta: dict[str, Any], catalog_path: str, adsr: Sequence[float | None] | None, voice: Voice | None, notes: dict[str, Any]) -> None:
    """The envelope page of a preset and the voice page behind it, as fractions within what the Field has written."""
    values = (list(meta.get("adsr") or []) + [0] * 8)[:8]
    ranges = adsr_ranges(catalog_path) or ENVELOPE_RANGES
    if adsr is not None:
        place(values, list(adsr)[:4], ranges)
        notes["adsr_ranges_used"] = [list(r) for r in ranges[:4]]
    if voice is not None:
        place(values, [None] * 5 + [voice.portamento, voice.bend_range, voice.volume], ranges)
        if voice.play_mode is not None:
            values[4] = PLAY_MODES[voice.play_mode]
            notes.setdefault("unverified", []).append(f"play mode {voice.play_mode} is written as {values[4]}, read off the Field's own presets and not yet heard")
        notes["voice"] = dict(zip([s.replace(" ", "_") for s in ENVELOPE_SHIFT], values[4:]))
    meta["adsr"] = [int(v) for v in values]


def adsr_ranges(catalog_path: str) -> list[tuple[int, int]] | None:
    """Observed [min, max] per envelope value across every synth example the catalog holds (the envelope is engine-independent)."""
    return value_ranges([e.get("adsr") for engine in read_catalog(catalog_path)["synth"].values() for e in engine.get("examples", [])])
