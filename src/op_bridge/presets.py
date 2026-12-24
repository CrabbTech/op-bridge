"""Read and write OP-1 field preset files.

A preset is an AIFF-C file with an `APPL` chunk whose payload is the four bytes `op-1`
followed by JSON. The JSON holds the engine type, knob values, envelope, FX and LFO. The
sound data (`SSND`) is a short sample for synth engines and the sample bank for sampler and
drum kits. Values in the JSON are integers, mostly 0 to 32767, some bipolar.

In its file mode the Field shows each slot as such a file, with every knob as it stands, and takes
one into a slot the same way (mtp.py, library.py).
"""
from __future__ import annotations

import json
import os
import re
import struct
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from .effects import EFFECTS
from .notes import DRUM_FIRST_NOTE, DRUM_KEYS, field_key_name

RAW_MAX = 32767

# Preset names as the Field writes them: the distinct names in the backups are at most 12 characters ("wobble pipes") and use
# only lowercase letters, digits, space, '-' and '#' ("baby string", "china whist", "2014-268#01", "de4d-mall").
PRESET_NAME_MAX = 12
NAME_DISALLOWED = re.compile(r"[^a-z0-9 \-#]+")


NAME_ON_SCREEN = 24          # the Field itself lets a preset be named longer than its own are, from firmware 1.6.7 on


def name_on_screen(name: str) -> str:
    """A name for the Field's screen: what it can write, without what it cannot, and not too long."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return " ".join(NAME_DISALLOWED.sub(" ", plain).split())[:NAME_ON_SCREEN].strip() or "sound"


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

def _read_chunks(data: bytes, cut: bool = False) -> tuple[bytes, list[tuple[bytes, bytes]]]:
    """The form type and the chunks of an AIFF file. A file shorter than its own headers say raises: the Field plays such a
    preset as silence or noise, and its settings, which come before the audio, would still read back as correct. With cut, only
    the first part of a file was read, on purpose."""
    if data[:4] != b"FORM" or len(data) < 12:
        raise ValueError("not an AIFF file")
    end = 8 + struct.unpack(">I", data[4:8])[0]
    if len(data) < end and not cut:
        raise ValueError(f"the file is cut short: {len(data)} of {end} bytes")
    pos = 12
    chunks: list[tuple[bytes, bytes]] = []
    while pos + 8 <= min(end, len(data)):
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


def parse_preset(data: bytes, cut: bool = False) -> PresetFile:
    """A preset from the bytes of its file, or with cut from the first of them: its settings come before its audio."""
    form_type, chunks = _read_chunks(data, cut)
    for cid, payload in chunks:
        if cid == b"APPL" and payload[:4] == b"op-1":
            return PresetFile(form_type=form_type, chunks=chunks, meta=json.loads(payload[4:].decode("utf-8").rstrip("\x00")))
    raise ValueError("no op-1 metadata chunk")


def read_preset(path: str) -> PresetFile:
    with open(path, "rb") as f:
        data = f.read()
    try:
        return parse_preset(data)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def preset_bytes(preset: PresetFile) -> bytes:
    """The file of a preset, with its settings as they are in `meta`."""
    payload = b"op-1" + json.dumps(preset.meta, separators=(",", ":"), sort_keys=True).encode("utf-8") + b"\n"
    if len(payload) & 1:
        payload += b" "
    chunks = [(cid, body) for cid, body in preset.chunks if not (cid == b"APPL" and body[:4] == b"op-1")]
    at = next((i for i, (cid, _) in enumerate(chunks) if cid == b"SSND"), len(chunks))         # before the audio, like the Field does
    return _write_chunks(preset.form_type, [*chunks[:at], (b"APPL", payload), *chunks[at:]])


def write_file(path: str, data: bytes) -> str:
    """Write a file whole or not at all, and only return once it is on the disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def write_preset(path: str, preset: PresetFile) -> str:
    return write_file(path, preset_bytes(preset))


# --------------------------------------------------------------------------- authoring

# --------------------------------------------------------------------------- templates

COMPRESSION_NAME = b"Signed integer (little-endian) linear PCM"


def comm_chunk(channels: int, frames: int, samplerate: int) -> bytes:
    """AIFC COMM chunk byte for byte like the Field writes it (64 bytes for the name TE uses)."""
    return struct.pack(">hIh", channels, frames, 16) + _ieee754_extended(samplerate) + b"sowt" + bytes([len(COMPRESSION_NAME)]) + COMPRESSION_NAME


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
    for key, lowest in (("knobs", -RAW_MAX - 1), ("adsr", 0), ("fx_params", -RAW_MAX - 1), ("lfo_params", -RAW_MAX - 1)):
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


# --------------------------------------------------------------------------- setting up a synth sound

# How far each encoder goes in a file, turned fully down and fully up. Measured on the owner's Field (firmware 1.7.6, 2026-12-22): all
# sixteen knobs of a sound at 0 and at 127 over MIDI, each time read back from its slot. All 141 presets that Field had written by
# then lie within. It plays a preset with a value outside as a plain sample. The LFO types midi and velocity are missing: no sound had one.
RANGES: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {
    "synth": {
        "cluster": ((3072, 17408), (0, 32767), (512, 24064), (3, 1638)),
        "digital": ((0, 32767), (2048, 26624), (-32768, 32767), (0, 32767)),
        "dimension": ((0, 32767), (0, 32767), (0, 32767), (0, 32767)),
        "dna": ((-29491, 32767), (4608, 12800), (0, 32767), (0, 32767)),
        "drwave": ((0, 24575), (0, 16383), (0, 16383), (0, 32767)),
        "dsynth": ((0, 32767), (0, 32767), (0, 32767), (0, 32767)),
        "fm": ((0, 32767), (0, 32767), (1024, 17408), (0, 32767)),
        "phase": ((0, 32767), (0, 29491), (0, 32767), (0, 32767)),
        "pulse": ((7808, 23168), (512, 16384), (0, 16384), (-16384, 16384)),
        "sampler": ((0, 32767), (0, 32767), (0, 32767), (0, 32767)),
        "string": ((64, 8256), (512, 24064), (0, 16384), (8256, 16448)),
        "vocoder": ((0, 32767), (0, 32767), (0, 32767), (0, 32767)),
        "voltage": ((0, 32767), (0, 32767), (0, 32767), (0, 32767)),
    },
    "fx": {
        "cwo": ((0, 32767), (0, 32767), (0, 32767), (0, 32767)),
        "delay": ((1024, 11264), (3276, 32767), (0, 16384), (0, 32767)),
        "fazer": ((0, 32767), (0, 32767), (0, 32767), (0, 32767)),
        "grid": ((1344, 16704), (1344, 16704), (0, 32767), (0, 32767)),
        "mother": ((0, 32767), (0, 32767), (0, 32767), (0, 32767)),
        "nitro": ((64, 16448), (-32768, 32767), (0, 20643), (64, 16448)),
        "phone": ((204, 20480), (3072, 17408), (1536, 16896), (0, 32767)),
        "punch": ((1344, 12480), (0, 32767), (1536, 25088), (0, 32767)),
        "spring": ((1344, 16448), (7744, 16448), (0, 16384), (0, 32767)),
        "terminal": ((0, 32767), (0, 32767), (0, 32767), (0, 32767)),
    },
    "lfo": {
        "element": ((1024, 7168), (-32767, 32767), (1024, 7168), (1024, 15360)),
        "random": ((0, 32767), (0, 32767), (1024, 7168), (0, 32767)),
        "tremolo": ((0, 32440), (-32767, 32767), (-32767, 32767), (0, 32767)),
        "value": ((0, 16384), (-32767, 32767), (1024, 11264), (1024, 15360)),
    },
}

# An effect or LFO as somebody has set it up: from factory presets, by the name behind each. The last four are not on any encoder.
START: dict[str, dict[str, tuple[int, ...]]] = {
    "fx": {
        "cwo": (3072, 3072, 4096, 32767, 0, 0, 0, 0),   # chord tilt
        "delay": (8000, 14368, 9438, 20044, 0, 0, 0, 0),   # china whist
        "fazer": (3690, 32767, 29695, 25595, 0, 0, 0, 0),   # sample of 3 s
        "grid": (7863, 8865, 13392, 16291, 8000, 8000, 8000, 8000),   # caterpillar
        "mother": (17000, 0, 30285, 11880, 0, 0, 0, 0),   # baby string
        "nitro": (500, 0, 10500, 16000, 0, 0, 0, 0),   # back bass
        "phone": (6098, 7104, 6336, 19455, 8000, 8000, 8000, 8000),   # whathump 2
        "punch": (9186, 0, 25088, 32767, 8000, 8000, 8000, 8000),   # bass phase
        "spring": (1816, 16448, 0, 32767, 8000, 8000, 8000, 8000),   # afterglow
        "terminal": (18203, 27621, 16368, 32767, 0, 0, 0, 0),   # holocene
    },
    "lfo": {
        "element": (4688, -16427, 5584, 14000, 0, 0, 0, 0),   # afterglow
        "random": (31743, 8888, 2496, 21705, 0, 0, 0, 0),   # basslines
        "tremolo": (6150, 963, 3921, 16000, 0, 0, 0, 0),   # baby string
        "value": (7680, 9225, 1024, 1520, 0, 0, 0, 0),   # back bass
    },
}

# The envelope page is the same for every engine; the four behind shift, which no MIDI message reaches, are as far as files have shown.
ENVELOPE_RANGES = ((64, 16320), (64, 16320), (0, 32767), (64, 16320), (2048, 14336), (64, 7872), (2048, 18432), (3276, 31589))


def place(values: list[int], fractions: Sequence[float | None], ranges: Sequence[tuple[int, int]]) -> list[int]:
    """Set each value a fraction is given for (0..1, None = leave alone) to where that falls in its encoder's range, and return
    which encoders those were, from 1."""
    done = []
    for i, (fraction, (lo, hi)) in enumerate(zip(fractions, ranges)):
        if fraction is not None:
            values[i] = int(round(lo + (hi - lo) * max(0.0, min(1.0, float(fraction)))))
            done.append(i + 1)
    return done


def _amount_encoders(lfo: str) -> list[int]:
    """The encoders that decide whether an LFO moves anything, from 0."""
    return [i for i, label in enumerate(LFO_TYPES.get(lfo, [])) if "amount" in label or "level" in label] or list(range(4))


def _is_set_up(block: str, kind: str, params: Sequence[int]) -> bool:
    """False for a block nobody has set up: an effect with every encoder on one value (the Field's import default is 8000
    throughout), or an LFO with its amounts at zero, which moves nothing."""
    first = list(params)[:4]
    return len(set(first)) > 1 if block == "fx" else any(first[i] for i in _amount_encoders(kind) if i < len(first))


def set_block(meta: dict[str, Any], block: Literal["fx", "lfo"], kind: str | None, active: bool | None, knobs: Sequence[float | None] | None, notes: dict[str, Any]) -> None:
    """The effect or LFO of a preset. A named type that the preset has already, set up, stays as it is; any other starts as a
    factory preset has it. `knobs` are fractions of each encoder's range. It is on or off as `active` says; without it, on when
    a type is named and otherwise as the preset had it."""
    named, name, params = kind is not None, "effect" if block == "fx" else "LFO", (list(meta.get(f"{block}_params") or []) + [0] * 8)[:8]
    if kind is not None:
        if kind not in START[block]:
            raise ValueError(f"unknown {name} {kind!r}; the bridge can set up: {', '.join(START[block])}" + (". The human can choose this one on the Field; keep_sound saves the sound, and based_on starts from it" if kind in LFO_TYPES else ""))
        if meta.get(f"{block}_type") != kind or not _is_set_up(block, kind, params):
            params = list(START[block][kind])
        meta[f"{block}_type"] = kind
    kind = str(meta.get(f"{block}_type"))
    if knobs is not None:
        if kind not in RANGES[block]:
            raise ValueError(f"how far the encoders of the {name} {kind!r} go has not been measured: turn them with set_parameters once the sound is loaded")
        place(params, knobs, RANGES[block][kind])
    meta[f"{block}_params"] = [int(v) for v in params]
    meta[f"{block}_active"] = bool(active) if active is not None else named or bool(meta.get(f"{block}_active"))
    if block == "lfo" and meta["lfo_active"] and not _is_set_up("lfo", kind, params):
        names = [f"lfo{i + 1} ({LFO_TYPES[kind][i]})" for i in _amount_encoders(kind)] if kind in LFO_TYPES else ["lfo2"]
        notes["lfo_hint"] = f"this LFO moves nothing yet: raise {' or '.join(names)} with set_parameters after loading, or with lfo_knobs here"


def set_envelope(meta: dict[str, Any], adsr: Sequence[float | None] | None, voice: Voice | None, notes: dict[str, Any]) -> None:
    """The envelope page of a preset and the voice page behind it, as fractions of what each goes to."""
    values = (list(meta.get("adsr") or []) + [0] * 8)[:8]
    if adsr is not None:
        place(values, list(adsr)[:4], ENVELOPE_RANGES)
    if voice is not None:
        place(values, [None] * 5 + [voice.portamento, voice.bend_range, voice.volume], ENVELOPE_RANGES)
        if voice.play_mode is not None:
            values[4] = PLAY_MODES[voice.play_mode]
            notes.setdefault("unverified", []).append(f"play mode {voice.play_mode} is written as {values[4]}, read off the Field's own presets and not yet heard")
        notes["voice"] = dict(zip([s.replace(" ", "_") for s in ENVELOPE_SHIFT], values[4:]))
    meta["adsr"] = [int(v) for v in values]
