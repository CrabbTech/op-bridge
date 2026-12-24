"""The op-bridge MCP server: lets a model wield a connected OP-1 field.

Runs over stdio (Claude Desktop, Claude Code, Cursor) or Streamable HTTP (claude.ai and ChatGPT
custom connectors, through a public HTTPS tunnel). Every tool talks to the real device.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import importlib.metadata
import ipaddress
import json
import logging
import math
import os
import select
import signal
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import numpy as np
from mcp import MCPError
from mcp.server import CacheHint, MCPServer
from mcp.server.mcpserver import AcceptedElicitation, Audio, CancelledElicitation, Context, DeclinedElicitation, Elicit, Image, Resolve
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field as Param, ValidationError   # Field is the OP-1 class here

from . import analysis as an, arrangement as AR, authoring as AU, drums as DR, effects as FX, gemini as GE, hearing as HE, kits as KT, knowledge, library as LB, listener as LI
from . import mtp, presets as P, sampler as SM, sequencers as SQ, soundcheck as SC, sounds as SO, speech as SP, tape as T
from .device import (CC, GONE, MAIN_MIX, Field, Recording, cc_number, cc_value_to_tempo, find_audio_input, find_midi_output, sounding_tracks,
                     tempo_cc_value, usb_layout)
from .jobs import Cancelled, Jobs, Job, check as jobs_check
from .player import SILENT, TakeResult, listening, play_score, sleep_until, strike
from .notes import drum_key_label, field_key_name, midi_to_name, pitch_to_midi
from .score import Score, cc_group, cc_refusal, clock_refusal, compile_events, max_polyphony, problems_in, tempo_problem, validate
from .seed import capture_seed as _capture_seed
from .session import (HOME, OWN_FILES, Config, DeviceLock, change_config, session_dir, list_sessions as _list_sessions, new_id, write_json, read_json, read_state,
                      update_state)

INSTRUCTIONS = """op-bridge controls a Teenage Engineering OP-1 field that is plugged into this computer.
Start with get_guide("quickstart") (five moves, a minute to read), then get_status. Start every song with
soundcheck(): it reads which sounds the slots hold now and listens to the ones it does not know. Other sounds
of the library go into any slot with load_sounds, and keep_sound saves one you or the human have shaped; none of
that takes hands. Scores follow get_guide("score"); the other guides (drums, arrangement, sounds, effects, sampler, sequencers, listening,
device, manual) are there for specific questions. Two modes: freeform (every tool) and guided (the human
owns settings and sets constraints; read them in get_status). Some steps need the human at the device
(select a tape track, enable a sequencer, toggle an effect): ask with the exact key presses from human_steps;
in a client that shows forms, the tools that record to tape and set_master_effect put that question to the
human themselves and stop if they decline.
Anything longer than about 25 s comes back at once as a job: poll
job_status(job_id) for the same result a direct call gives, and send no other device calls meanwhile.
For descriptions of recorded audio by a model that hears, use listen_to_take; see get_guide("listening");
hear_take hands the audio itself to a client that takes audio input.
Measurements are not listening. Audio-model descriptions can also be wrong;
compare stems and variants before changing an arrangement. Words are optional; nothing here assumes a vocal."""


def _version() -> str:
    try:
        return importlib.metadata.version("op-bridge")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


# The tool, prompt and resource lists never change while the server runs, so a client may keep them for an hour (MCP cache
# hints). Resource contents belong to this machine and session: private, and fresh for five minutes.
_STATIC = CacheHint(ttl_ms=3_600_000, scope="public")
CACHE_HINTS = {"tools/list": _STATIC, "prompts/list": _STATIC, "resources/list": _STATIC, "resources/templates/list": _STATIC,
               "server/discover": _STATIC, "resources/read": CacheHint(ttl_ms=300_000, scope="private")}


def _untitled(schema: Any, names: bool = False) -> Any:
    """A JSON schema without its titles; `names` marks a mapping whose keys are names, where "title" may be one of them."""
    if isinstance(schema, dict):
        return {k: _untitled(v, not names and k in ("properties", "$defs")) for k, v in schema.items() if names or k != "title"}
    return [_untitled(v) for v in schema] if isinstance(schema, list) else schema


class _Server(MCPServer):
    async def list_tools(self):
        """The tool list as the SDK makes it, minus the titles generated from parameter names ("Fx Knobs" for fx_knobs). They
        say nothing the names do not, and took a tenth of a list that many clients send to the model with every request."""
        return [t.model_copy(update={"input_schema": _untitled(t.input_schema), "output_schema": _untitled(t.output_schema)})
                for t in await super().list_tools()]

    async def call_tool(self, name, arguments, context=None):
        """Refuses an argument the tool does not have, which the SDK would drop without a word: a misspelt one would leave its
        default in force. A tool that takes none lets it pass, because some clients fill in one of their own there."""
        tool = self._tool_manager.get_tool(name)
        takes = list(tool.parameters.get("properties", {})) if tool else []
        unknown = [a for a in arguments if a not in takes]
        if takes and unknown:
            raise ToolError(f"{name} has no argument {', '.join(map(repr, unknown))}; it takes {', '.join(takes)}")
        return await super().call_tool(name, arguments, context)


_server = _Server("op-bridge", title="OP-1 field bridge", instructions=INSTRUCTIONS, version=_version(), cache_hints=CACHE_HINTS)


class _Registrar:
    """Wraps every tool so refusals and device errors reach the model as readable tool errors."""

    def __init__(self, server):
        self._s = server

    def __getattr__(self, name):
        return getattr(self._s, name)

    def tool(self, **kw):
        def deco(fn):
            kw.setdefault("title", fn.__name__.replace("_", " ").capitalize())   # the label a client shows for the tool
            @functools.wraps(fn)
            def wrapped(*a, **k):
                try:
                    return fn(*a, **k)
                except (ToolError, MCPError):
                    raise
                except Exception as e:
                    # every failure reaches the model with its text: a refusal, a bad value, and equally a PortAudio or
                    # MIDI port error from an unplugged Field, which the SDK would otherwise reduce to "Error executing tool"
                    raise ToolError(f"{type(e).__name__}: {e}") from e
            return self._s.tool(**kw)(wrapped)
        return deco


mcp = _Registrar(_server)
_device_lock = DeviceLock()

# Tool annotations: hints for the client, not enforcement. RW adds something (a take, a sound of the library, a note) and overwrites
# nothing; SETS writes a value that repeating the call leaves unchanged; OVERWRITES replaces something no MIDI message brings
# back (a patch, a slot, tape). open_world marks the tools that may call a network service.
RO = ToolAnnotations(read_only_hint=True, open_world_hint=False)
RW = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
SETS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
OVERWRITES = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

# Parameter types the tools share. The schema a client sees carries the limits, so a wrong kind, slot or value is refused
# before the handler runs, with the allowed values in the error.
Kind = Literal["synth", "drum"]
Slot = Annotated[int, Param(ge=1, le=8, description="sound slot 1-8")]
OnKind = Annotated[Kind | None, Param(description="the sound to load for it first, together with slot; without them it plays on whatever is loaded")]
Track = Annotated[int, Param(ge=1, le=4, description="tape track 1-4")]
ForTrack = Annotated[int | None, Param(ge=1, le=4, description="the tape track it is meant for: when another one is selected, nothing is recorded and the reply says so. Without it, the selected one")]
Layer = Annotated[bool, Param(description="true adds the part to what the track already plays at that place; otherwise nothing is recorded over an earlier take, and the call says that there is one")]
TapeBar = Annotated[int, Param(ge=1, le=270, description="bar of the tape on which beat 0 falls, in bars of 4 beats at the score's tempo; 1 is the start of the tape")]
CCValue = Annotated[int, Param(ge=0, le=127)]
Velocity = Annotated[int, Param(ge=1, le=127)]
FxType = Literal[tuple(sorted(FX.EFFECTS))]                                                      # the Field's ten effects
TapeAction = Literal[tuple(sorted(T.TAPE_ACTIONS))]
Seconds = Annotated[float, Param(gt=0, le=30, description="seconds")]
Pattern = Annotated[dict[str, Any], Param(description='a drum grid document, the format of get_guide("drums")')]
Arrangement = Annotated[dict[str, Any], Param(description='an arrangement graph of sections, parts and automation, the format of get_guide("arrangement")')]


def _cfg() -> Config:
    return Config.load()


def _field(cfg: Config, audio: dict[str, Any] | None = None) -> Field:
    f = Field(channel=cfg.midi_channel - 1, audio=audio)
    if not f.connected:
        raise RuntimeError(_shows_files() or "OP-1 field not found over USB MIDI. Connect it with USB-C and leave it in normal mode (not disk or MTP mode).")
    return f


def _shows_files() -> str | None:
    """What to do about a Field that is on USB but shows its files, None for any other. A bridge that was killed in the middle of a
    visit leaves it like that."""
    return "the Field is showing its files over USB (its connect screen), so it plays nothing. soundcheck(play=false) takes it out of that; when the human is using it with Field Kit just now, ask them first" if mtp.mode() == "files" else None


JOBS = Jobs()
SYNC_LIMIT = float(os.environ.get("OP_BRIDGE_SYNC_LIMIT", "25"))   # seconds a tool call may take before the work becomes a job

# Over HTTP the tools that take a file path read only what lives under OP_BRIDGE_HOME, where every session's takes, seeds,
# samples and backups are, so a client that has the URL cannot read other files on this computer through them. run() sets
# it from the command line (on over HTTP, off over stdio, unless asked otherwise); get_status reports it.
CONFINED = False


def _confine(path: str) -> str:
    """A file path a tool was given, with ~ expanded. When the server is confined, the file's real path, refused outside
    OP_BRIDGE_HOME before anything looks for it (so a remote client cannot probe for files either)."""
    given = os.path.expanduser(str(path))
    if not CONFINED:
        return given
    root = os.path.realpath(HOME)
    real = os.path.realpath(given)
    if real != root and not real.startswith(root + os.sep):
        raise PermissionError(f"{path} is outside OP_BRIDGE_HOME ({HOME}): this server is confined to the takes, seeds, samples and "
                              "backups of its sessions (an id, or a path under that folder) because it serves remote clients "
                              "(--confine-paths, on over HTTP)")
    return real


def _busy() -> RuntimeError:
    """What to raise when something else holds the Field: it names the work that does."""
    if JOBS.over:
        return RuntimeError("the server is about to end")
    if _device_lock.elsewhere:
        return RuntimeError("another op-bridge server is using the Field: a second chat or app that is connected to it, most likely. Retry in a moment")
    if (holder := _device_lock.holder) is None:
        return RuntimeError("the Field is busy with another call; retry in a moment")
    j = holder.snapshot()
    if not holder.background:
        return RuntimeError(f"the Field is busy with another call ({j['kind']} '{j['name']}', about {j['remaining_seconds']} s left): retry then, or panic() stops it")
    return RuntimeError(f"the Field is busy with job {j['job_id']} ({j['kind']} '{j['name']}', {j['stage']}, about {j['remaining_seconds']} s left): poll job_status, or cancel_job, then retry")


def _take_the_field(job: Job | None) -> None:
    """Hold the Field for one call. A direct call waits three seconds for it and then fails with a message naming the job that
    holds it, instead of hanging until the client gives up; a background job waits thirty. A server that ends begins nothing."""
    if JOBS.over or not _device_lock.acquire(timeout=30.0 if job and job.background else 3.0):
        raise _busy()
    _device_lock.holder = job


_playing: Field | None = None           # the Field while the bridge plays it, to be let go when the server ends
_cut_off: set[tuple[str, int, int]] = set()     # what it had set going when the Field was unplugged in the middle


@contextlib.contextmanager
def _device(cfg: Config, job: Job | None = None):
    """The connected Field, held exclusively."""
    global _playing, _cut_off
    _take_the_field(job)
    try:
        with _field(cfg) as f:
            _playing, there = f, not mtp.gone()
            if _cut_off:                # it has a battery, so it has gone on by itself
                f.end(_cut_off)
                _cut_off = set()
            try:
                yield f
            finally:
                if f.begun and there and mtp.gone():
                    _cut_off = f.begun
    finally:
        _playing = None
        _device_lock.release()


def _await(look: Callable[[], Any], seconds: float) -> Any:
    """What `look` returns once that is something, or the last nothing it returned when the time is over."""
    until = time.monotonic() + seconds
    while not (seen := look()) and time.monotonic() < until:
        time.sleep(0.05)
    return seen


def _is_back(tells: bool, seconds: float = 15.0) -> bool:
    """Whether the Field has come back from its files, waiting for it. USB is asked first, when that `tells`, because it costs
    nothing: it is away from there for a second or two, and when it stays away for longer, somebody has unplugged it or switched it
    off, and that is raised."""
    seen = begin = time.monotonic()
    while (now := time.monotonic()) < begin + seconds:
        there = mtp.mode() if tells else "plays"
        if there == "plays" and find_midi_output() and find_audio_input():
            return True
        if there:
            seen = now
        elif now - seen > 5.0:
            raise RuntimeError(GONE)
        time.sleep(0.2)
    return False


_left_files_at = 0.0


@contextlib.contextmanager
def _files(cfg: Config, job: Job | None = None):
    """A visit to the Field's files, held exclusively like _device: the Field shows its connect screen and is silent for the few
    seconds it takes, then it is back where it was, with every knob as it stood. Not while its tape runs: a take would be lost."""
    global _left_files_at
    if not mtp.UsbPipe.possible:
        raise RuntimeError("the bridge reaches the Field's files on a Mac only")
    _take_the_field(job)
    pipe, asked, trouble, tells = None, False, "", mtp.mode() is not None
    try:
        time.sleep(max(0.0, _left_files_at + 1.0 - time.monotonic()))
        try:
            pipe = mtp.UsbPipe.find()                       # the human may have opened the mode by hand
            for _ in range(2):                              # once in some sixty times it took no notice of the message
                if pipe or asked and mtp.mode() != "plays":
                    break
                with _field(cfg) as f:
                    if (runs := f.tape_runs()) is None:
                        raise RuntimeError("the bridge cannot tell whether the Field's tape is running, which reading its files would stop, because USB audio is set to 2 channels. Ask the human: " + HUMAN_STEPS["usb_audio_mode"])
                    if runs:
                        raise RuntimeError("the Field's tape is running, and reading its files would stop it: call tape(\"stop\") first, when the human agrees")
                    f.show_files()
                asked, pipe = True, _await(mtp.UsbPipe.find, 6.0)
            if pipe is None:
                raise RuntimeError("the Field did not open its files. Ask the human: " + HUMAN_STEPS["open_files"])
            files = mtp.FieldFiles(pipe, _cancel(job))
            try:
                yield files
            finally:
                files.close()
        except mtp.FileModeError as e:
            trouble = f"{e}. "
            if isinstance(e, mtp.Stalled):
                raise mtp.Stalled(f"{e}. Try again. When it happens a second time, ask the human to switch the Field off and on") from e
            raise
        finally:
            _left_files_at = time.monotonic()
            if (pipe or asked) and not _is_back(tells):
                raise RuntimeError(f"{trouble}The Field has not come back from its file mode. Ask the human: {HUMAN_STEPS['field_stuck']}")
    finally:
        _device_lock.release()


def _read_slots(cfg: Config, job: Job | None, wanted: list[str], fetch: bool = True) -> dict[str, Any]:
    """Read off the Field which sounds these slots hold, and return the library with that in it. With fetch, sounds it does not
    have yet come into it, also those the human has saved in folders on the Field; what one visit does not allow waits for the
    next, or for the next call."""
    left = list(wanted)
    for _ in range(3):
        with _files(cfg, job) as files, OWN_FILES:
            known = LB.load(HOME)
            left = LB.look(HOME, known, files, left, fetch)
            if fetch and not left:
                LB.fetch_own(HOME, known, files)
            LB.save(HOME, known)
        if not left:
            break
        jobs_check(_cancel(job))
    update_state(turned={place: {} for place in wanted})            # that is in what was read
    return known


@contextlib.contextmanager
def _sound_put_back(cfg: Config, job: Job | None):
    """Select the sound the bridge last had the Field on again when the block is over, where it may select one."""
    before = read_state()
    try:
        yield
    finally:
        if cfg.allows("sound_select") and before.get("mode") and before.get(f"{before['mode']}_slot"):
            with contextlib.suppress(OSError, RuntimeError), _device(cfg, job) as f:         # when the Field is gone, the slots' errors say so
                _load(f, before["mode"], int(before[f"{before['mode']}_slot"]))


def _load(f: Field, kind: str, slot: int | None = None) -> None:
    """Load a sound slot, or only switch the Field to synth or drum mode when no slot is named, and give it time to do so."""
    if slot is None:
        f.set_mode(kind); time.sleep(0.1)
    else:
        (f.select_synth_slot if kind == "synth" else f.select_drum_slot)(slot); time.sleep(0.4)


_NOT_LOADED = "sound select is reserved for the human, so no sound is loaded for this: it plays on whatever the Field has"


def _loading(cfg: Config, kind: str, slot: int | None) -> tuple[bool, list[str]]:
    """Whether a tool that plays loads its sound first, and what is in the way when guided mode keeps the slot for the human. A
    call that names no slot only switches the mode, and where sound select is reserved it plays on what the human has loaded."""
    if slot is None and not cfg.allows("sound_select"):
        return False, []
    try:
        cfg.check_slot(kind, slot)
    except PermissionError as e:
        return False, [str(e)]
    return True, []


def _on_kit(kind: str | None = None) -> bool:
    """Whether notes sent now are the keys of a drum kit, as far as the bridge knows: by the kind of sound a call names, else by
    what the Field was last set to. This names keys and grades takes; the session's key asks _percussion."""
    return (kind or read_state().get("mode")) == "drum"


def _percussion(kind: str | None = None, loads: bool = False, drums_only: bool = False) -> bool:
    """Whether a score is free of the session's key because it plays a drum kit: it is a drum pattern, the call loads a drum
    sound for it, or the bridge itself last put the Field on one. It is not enough that a part says it is for drums, or that
    set_device_state or detect_mode did: that could be said of a synth, and would lift the human's limit."""
    if kind == "synth":
        return False
    state = read_state()
    return drums_only or (kind == "drum" and loads) or (state.get("mode"), state.get("mode_source")) == ("drum", "bridge")


def _keys(kind: str | None, slot: int | None, names: list[str | int]) -> list[int]:
    """The MIDI notes a tool was asked to play. On a synth the names are standard ones (C4 = 60); on a drum kit they are
    whatever a pattern row can be called: a role in the slot's saved map (BD, SN ...) or the Field's name for the key."""
    if not names:
        raise ValueError("give at least one note")
    if kind != "drum":
        return [pitch_to_midi(n) for n in names]
    saved = _kit_map(slot)[0] if slot else None
    kit = DR.KitNames(DR.DEFAULT_KIT_MAP if saved is None else saved.for_patterns())
    return [kit.resolve(n, f"note {i}")[1] for i, n in enumerate(names, 1)]


def _key_label(kind: str | None, midi: int) -> str:
    return drum_key_label(midi) if kind == "drum" else midi_to_name(midi)


def _stage(job: Job | None, text: str) -> None:
    if job is not None:
        job.stage = text


def _cancel(job: Job | None):
    return job.cancel if job is not None else None


def _run_or_job(kind: str, name: str, expected_seconds: float, wait: bool | None, work) -> dict[str, Any]:
    """Run `work(job)` inline when it fits in a tool call, else on a background job. wait=True forces inline
    (the caller accepts the client's timeout), wait=False forces a job, None decides by expected length."""
    if wait is True or (wait is None and expected_seconds <= SYNC_LIMIT):
        return JOBS.run(kind, name, expected_seconds, work)
    job = JOBS.start(new_id(f"job-{name}"), kind, name, expected_seconds, work)
    return {"job_id": job.id, "status": "running", "kind": kind, "expected_seconds": round(expected_seconds, 1),
            "note": f"about {expected_seconds:.0f} s of work, longer than a chat tool call allows, so it runs in the background: poll job_status(\"{job.id}\") every few seconds until status is done; its result is exactly what a direct call returns. cancel_job stops it and releases the notes."}


def _expected(s: Score, extra: float = 2.5, tape: bool = False) -> float:
    return float(s.seconds()) + 0.5 + extra + (9.0 if tape else 0.0)       # the tape is wound three times, and the part's first seconds are listened to before and after


def _sess_dir(cfg: Config) -> str:
    return session_dir(cfg.current_session)


def _id(take_id: str) -> str:
    """A take, seed or audition id as a bare file stem: nothing that could name another folder."""
    if not take_id or take_id in (".", "..") or any(c in take_id for c in "/\\\x00"):
        raise ValueError(f"{take_id!r} is not a take id (list_takes and list_seeds show them)")
    return take_id


def _recent_ids(folder: str) -> list[str]:
    """Ids of the records in a takes or seeds folder, oldest first by file time."""
    files = [f for f in os.listdir(folder) if f.endswith(".json")]
    files.sort(key=lambda f: os.path.getmtime(os.path.join(folder, f)))
    return [f[:-5] for f in files]


def _score(score: Score | dict[str, Any] | str) -> Score:
    """A Score from what a tool received: the validated model over MCP, a dict or JSON text from Python callers."""
    if isinstance(score, Score):
        return score
    if isinstance(score, str):
        score = json.loads(score)
    return Score.model_validate(score)


def _human(audio: dict[str, Any] | None, told: dict[str, Any]) -> list[str]:
    """What the human could set on the Field so that the bridge hears and knows more."""
    notes = []
    a = audio
    if a is not None and a["inputs"] < 10:
        notes.append("USB audio mode is %d channel; set it to 10 channel (10CH) in COM > T1 > system > USB MODE to capture the main mix as well as the tracks." % a["inputs"])
    if told and not told.get("tempo_bpm"):
        notes.append("the Field sends no MIDI clock, so its tempo is unknown when somebody changes it by hand: " + human_steps("sync_mode"))
    return notes


# ------------------------------------------------------------------ status, knowledge, session

def _ask_the_field(cfg: Config, midi: str | None, audio: dict[str, Any] | None) -> dict[str, Any]:
    """What the Field tells: its firmware, its tempo while it sends MIDI clock, and the selected tape track while the tape stands
    still. {} when it is not there, only `busy` when something plays on it. The tempo goes into the state, where the tools look
    for it."""
    if not midi:
        return {}
    if not _device_lock.acquire():
        return {"busy": True}
    try:
        with _field(cfg, audio) as f:
            told = f.ask()
            with contextlib.suppress(Exception):
                told["tape_track"] = f.selected_track()
    except Exception:           # a port that will not open must not cost the caller the rest of the status
        return {}
    finally:
        _device_lock.release()
    if told["tempo_bpm"]:
        update_state(tempo_bpm=told["tempo_bpm"], source="field")
    return told


@mcp.tool(annotations=RO)
def get_status() -> dict[str, Any]:
    """Connection state of the OP-1 field, its firmware, tempo and selected tape track as it tells them, bridge mode and constraints, current session, and how much is known about the sounds. Call this first."""
    cfg = _cfg()
    midi = find_midi_output(); audio = find_audio_input()
    told = _ask_the_field(cfg, midi, audio)
    d = _sess_dir(cfg)
    takes = _recent_ids(os.path.join(d, "takes"))
    seeds = _recent_ids(os.path.join(d, "seeds"))
    return {
        "field": {"midi_port": midi, "audio_device": audio and audio["name"], "usb_audio_channels": audio and audio["inputs"],
                  "usb_layout": usb_layout(audio["inputs"]) if audio else None, "midi_channel": cfg.midi_channel, "firmware": told.get("firmware"),
                  "tape_track": told.get("tape_track"),
                  "connected": bool(midi and audio), "hint": None if (midi and audio) else _shows_files() or "no OP-1 MIDI port and audio device on this computer: connect the Field over USB-C and leave it in normal mode"},
        "mode": cfg.mode,
        "field_state": read_state(),
        "field_state_note": ("the tempo was read off the Field's own clock just now; " if told.get("tempo_bpm") else "")
                            + "the rest is what the bridge last set or was told (set_device_state): the Field does not say which mode or sound it is on, so changes made by hand are unknown",
        "constraints": cfg.constraints.__dict__,
        "jobs_running": [j.snapshot() for j in JOBS.running()],
        "session": cfg.current_session, "takes": takes[-20:], "seeds": seeds[-20:],
        "samples": _list_samples(d)[-20:],
        "sounds": _sounds_known(),
        "latency_ms": cfg.latency_ms,
        "notes_for_human": _human(audio, told),
        "listeners": {"local": {k: v for k, v in LI.status(HOME).items() if k in ("available", "reason", "setup", "note")},
                      "gemini": {**{k: v for k, v in LI.status(HOME, "gemini").items() if k in ("configured", "reason", "default_model", "models")},
                                 "passed_our_test": {q.name: models for q in (HE.SOUND, HE.KIT) if (models := HE.proven(HOME, q))}}},
        "home": HOME,
        "file_access": ("confined: the tools that take a file path read only under OP_BRIDGE_HOME (--confine-paths)" if CONFINED
                        else "unconfined: the tools that take a file path read any WAV on this computer"),
    }


def _sounds_known() -> dict[str, Any]:
    """How much the bridge knows about the sounds, for the status: sounds() has the rest."""
    known = LB.load(HOME)
    read = [there["at"] for there in known["slots"].values()]
    return {"in_library": {kind: len(LB.in_library(known, kind)) for kind in LB.KINDS}, "library_folder": LB.folder(HOME),
            "slots_last_read": min(read) if len(read) == 16 else f"{len(read)} of 16 slots ever: soundcheck() reads them", "see": "sounds()"}


def _list_samples(session_d: str) -> list[dict[str, Any]]:
    """The cuts sample_from_take made in a session: WAV basenames with their length, oldest first."""
    d = os.path.join(session_d, "samples")
    if not os.path.isdir(d):
        return []
    out = []
    for f in sorted(os.listdir(d)):
        if not f.lower().endswith(".wav"):
            continue
        entry: dict[str, Any] = {"file": f}
        try:
            import soundfile as sf
            info = sf.info(os.path.join(d, f))
            entry["seconds"] = round(info.frames / info.samplerate, 3)
        except Exception:
            pass
        out.append(entry)
    return out


GuideTopic = Literal["quickstart", "overview", "score", "drums", "arrangement", "sounds", "effects", "sampler", "sequencers", "listening", "midi", "device", "manual"]


@mcp.tool(annotations=RO)
def get_guide(topic: GuideTopic = "overview", section: int | None = None) -> str:
    """Reference for wielding the Field: quickstart (a piece in five moves), overview (the Field in a page; items verified on the device are marked *), score (the score format), drums (the grid notation), arrangement (the graph format), sounds (what is known about each and how to choose), effects (the ten effects, LFOs, the mixer and the master bus), sampler (both samplers and the resampling loop), sequencers (the seven sequencers and what MIDI drives), listening (the soundcheck, a model that hears, and what to believe), midi and manual (TE's references, if added locally), device (what was verified on the real Field). device and manual are long: without a section they return their contents, with section=n that section of the brief or page of the manual."""
    return knowledge.guide_part(topic, section)


@mcp.tool(annotations=RO)
def search_manual(query: str) -> str:
    """Search Teenage Engineering's OP-1 field user guide (firmware 1.7) for a word or phrase; when no page has the phrase, for pages with all its words. Returns passages with page numbers; get_guide("manual", section=page) reads the whole page."""
    return knowledge.manual_search(query)


# Sampling on the device, from the firmware 1.7 manual (pages 12, 21, 40, 41 and 54). No entry may contain a percent sign:
# human_steps formats entries that hold "%d" with the MIDI channel.
SAMPLING_STEPS: dict[str, str] = {
    "sample_from_input": "Load a sampler sound first: in synth mode hold shift and press a key 1-8 and choose the sampler engine with the blue encoder, or in drum mode load a drum kit. Press the input key (the top right key with the mic symbol) to prepare sampling; hold shift and press input to open the input screen and turn the blue encoder to the source: built-in microphone or line in, FM radio, usb audio (the computer's audio output), or ear (the Field's own output, for resampling what it plays). Ochre sets stereo or mono for line in, gray the recording threshold, orange the input gain; press input again to confirm. Hold any key while the sound plays (in drum mode the manual does not say where the recording lands; report which key plays it), release it, then play the keyboard and trim the start and end points with the encoders. Tell the model which slot holds the new sample so it can audition it, and save it by holding the sound key for two seconds.",
    "lift_tape_to_sampler": "In tape mode select the track with T1-T4 and press the lift key (lift / erase): the take under the playhead is lifted into memory; with a loop active (loop in and loop out on keys 1 and 2, loop on with key 3) shift + lift (lift all) lifts every track inside the loop. Then switch to synth mode with a sampler sound loaded, or to drum mode with a drum kit, and press drop. The firmware 1.7 manual documents lift and drop for tape takes and for preset files only, so tell the model whether the waveform appeared in the sampler. The bridge's own route needs no lift: play or record_to_tape with the USB capture, then sample_from_take and author_sampler_preset.",
    "drop_sample_to_tape": "Press tape and choose the track with T1-T4, then let the model record the key that holds the sample with record_to_tape. By hand: move the playhead with the arrow keys, hold shift and press record to arm, play the key, and press stop. Lifted-take route: with a take in memory from the lift key, press drop in tape mode to place it at the playhead; shift + drop (merge drop) merges lifted tracks onto a single track. Whether the sound of a sampler slot can be lifted from the synth or drum screen is not in the firmware 1.7 manual: try the lift key there and report what happens.",
}


# Exact key presses for what only the human can do, by topic. Entries holding "%d" are formatted with the MIDI channel.
HUMAN_STEPS: dict[str, str] = {
    "arm_recording": "Needed only where the bridge cannot start a recording itself, which takes firmware 1.7.6 and the Field's clock (sync_mode). In tape mode, choose the track with T1-T4, move to where the take should start, then hold shift and press record to arm. The first incoming note starts recording. (Pressing play on an armed track gives a count-in first, if COUNT IN is on under shift + COM, T1, system; the bridge does not need that.) The bridge stops the tape when the take ends.",
    "select_track": "Press tape, then T1, T2, T3 or T4. The live synth or drum is heard and recorded on that track.",
    "open_files": "Hold shift and press COM (the output key), then press T4 without shift: the Field shows its connect screen, and the bridge can read its sounds. Then call the tool again; the Field goes back by itself. The bridge does this alone from firmware 1.7.3 on, so by hand it is needed only when that fails.",
    "field_stuck": "Unplug the USB cable, switch the Field off with the power switch on its side, wait five seconds, switch it on and plug it in again. Do not hold COM meanwhile and choose no reset, which would erase the tapes. Then look whether tapes and sounds are there.",
    "usb_audio_mode": "Hold shift and press COM, press T1 for system settings, select system with the blue encoder, USB MODE with ochre, and turn orange to 10CH (main stereo plus tape tracks 1-4).",
    "usb_noise": "If a hum or whine comes in over the USB cable, hold shift and press COM, then press the orange encoder: it toggles USB charging, and the manual says switching it off can remove noise from USB. The Field then runs on its battery.",
    "midi_settings": "Hold shift and press COM, press T1, select midi. Set the MIDI channel (the bridge uses channel %d), clock to out or both (the bridge reads the tempo off it), notes to both (the bridge plays them, and the sequencers' notes come back), other to both. The monitor entry shows incoming MIDI.",
    "ctrl_mode": "Hold shift and press COM, press T2. The Field becomes a MIDI controller: keys send notes, encoders send CCs. Holding shift, blue sets the MIDI channel, ochre relative or absolute encoders, gray the octave. Press shift and COM again to leave.",
    "load_preset": "In synth or drum mode hold shift and press a key 1-8, pick the engine with the blue encoder and the preset with ochre, press the key again to confirm.",
    "save_preset": "Hold the sound key 1-8 for two seconds to save a snapshot of the current sound. The file lands in the snapshot folder, named by the Field's internal date (manual page 10); shift + 1-8 opens the browser to find it.",
    "tape_style": "Hold shift and press tape to open the tape browser. Turn ochre to the tape and blue to its style: studio 4-track (15 inches per second, cleanest), vintage 4-track (7 1/2), porta 4-track (3 3/4, cassette) or disk mini. Tapping an encoder acts on the tape: blue renames it, ochre loads it, gray makes a new one, orange erases or deletes it, so leave orange alone unless the tape may go. Each style colours the recordings in its own way, so choose it before the first take.",
    "tape_undo": "Press tape, then hold the tape key and press the left arrow to undo the last tape recording or edit; tape + right arrow redoes it. Ask for it when a take went onto the wrong track or over something worth keeping.",
    "tape_edit": "In tape mode pick the track with T1-T4 and move the playhead with the arrow keys (shift + arrow jumps between beat markers; shift + stop sets the tape grid from 1 bar down to 8ths). Lift takes the take under the playhead off the tape into memory (and so erases it there), drop puts the last lifted take down at the playhead; the split key (scissors) cuts a take at the playhead, and shift + split joins two nearby takes on a track. Shift + blue encoder slides a take along the tape. Tape + left arrow undoes a mistake.",
    "tape_bounce": "Frees three tracks by merging all four onto one. In tape mode set the loop around the part (key 1 = loop in, key 2 = loop out, key 3 = loop on), hold shift and press lift: every take inside the loop comes off all four tracks into memory. Choose the track that should hold the mix with T1-T4, put the playhead at the loop start, hold shift and press drop: the four land on that one track, merged. The separate parts are gone from the tape afterwards, so let the model run backup_tape first; tape + left arrow undoes a mistake.",
    "tape_tricks": "In tape or mixer mode the sound keys 1-8 are tape tricks: 1 sets the loop in point, 2 the loop out point, 3 toggles the loop, 4 is a break (stops the tape), 5 reverses it, 6 chops (a tempo-locked repeat), 7 and 8 are two memos that store and recall settings. Shift + play plays the tape in reverse. They are performed by hand; to keep them, start a mixdown first (human_steps mixdown) or let the model capture the USB audio with backup_tape while you play them.",
    "master_eq": "Press the mixer key, then T2. Blue, ochre and gray turn low, mid and high; orange sets how much EQ is applied. Tapping blue, ochre or gray switches that band on or off and tapping orange switches the whole EQ, which no MIDI message does: if eq_low, eq_mid or eq_high change nothing over MIDI, look here whether the band or the EQ is switched off.",
    "mixdown": "Press the output key, choose MIXDOWN with the blue encoder, then press T4 to record everything you play or play back; T2 stops it and T1 plays it. T3 changes between side A and side B, one recording of up to six minutes each. Both are files reachable over MTP (shift + COM, then T4 without shift).",
    "randomize": "With a sound loaded, hold shift and press drop to randomize it.",
    "vocoder_setup": "In synth mode hold shift and press a sound key, choose vocoder with the blue encoder, pick a preset and confirm. Then hold shift and press the input key (mic symbol), turn the blue encoder to usb audio, and press the input key so the input is on; set the input gain to the middle. The Mac's speech then arrives as the vocoder's modulator.",
    "enable_endless": "Press drum (or synth), choose the sound, then hold shift and press the sequencer key, pick endless with the blue encoder and confirm. The sequencer key toggles it on and off. Set the note value with the blue encoder on the endless screen before entering steps.",
    "input_to_tape": "Verified 2026-09-28. Hold shift and press the input (mic) key and choose usb audio with the blue encoder; press tape and pick the track with T1-T4; press the input key while in tape mode so the external audio is on (in tape mode the key routes external audio to the mix and tape; from the input screen or synth mode it only feeds the vocoder and sampler); set the gain with orange. The model then records with stream_to_tape. Before firmware 1.7.6 start the recording by hand: move to where it should begin, hold record and press play, let the model call stream_to_tape(start='now') at once, and press stop at the end. Press the input key again afterwards to switch the external audio off.",
    "toggle_effect": "With the sound loaded, press T3 to show its effect page; pressing T3 again toggles the effect on or off (the page dims when off). No MIDI message does this. The bridge sees it in the slot's file: after a soundcheck, sounds shows the effect of a slot with (off) behind it when it is off. If the FX encoders change nothing, ask for T3, or load a copy with the effect on: author_synth_preset(name, based_on=the sound, fx_active=true, slot=its slot).",
    "revert_preset": "From firmware 1.7.6 on revert_sound does this. By hand: with the changed sound loaded, hold shift and press the synth key (the waveform icon); for a drum sound hold shift and press the drum key. The Field discards every change to the active sound and reloads its saved preset. load_sounds puts any sound of the library back into the slot as well.",
}
HUMAN_STEPS.update(SAMPLING_STEPS)
HUMAN_STEPS.update(SQ.HUMAN_STEPS)
HumanStepTopic = Literal[tuple(sorted(HUMAN_STEPS))]


@mcp.tool(annotations=RO)
def human_steps(topic: HumanStepTopic) -> str:
    """Exact key presses for things only the human can do on the Field: arm a track, select a track, tape undo, editing, bouncing and tape tricks, USB audio mode, MIDI settings, load or save a preset, sampling, setting up each sequencer, toggling an effect, the master EQ switches, reverting a preset, and more; the topics are this parameter's allowed values. In a client that shows forms, the tools that record to tape, install_presets and set_master_effect put their step to the human themselves."""
    cfg = _cfg()
    if topic not in HUMAN_STEPS:   # unreachable over MCP, where the schema lists the topics; kept for Python callers
        return "unknown topic; known: " + ", ".join(sorted(HUMAN_STEPS))
    text = HUMAN_STEPS[topic]
    return text % cfg.midi_channel if "%d" in text else text


# ------------------------------------------------------------------ asking the human through the client

# Some steps only hands can do. A client that can show the human a form (MCP elicitation) is asked inside the tool call,
# with the key presses from HUMAN_STEPS; the resolvers below run before the tool body and return None on a client without
# forms, so the tool then behaves as before: it runs, and its result says what to ask the human. The models are the forms.

class TapeReady(BaseModel):
    """Confirmation that the Field's tape is ready for a part."""
    track: Literal["T1", "T2", "T3", "T4"] | None = Param(default=None, description="the selected tape track")
    ready: bool = Param(description="what the message asks for is done: the track is selected, and armed if it says so")


class InputReady(BaseModel):
    """Confirmation that the Field's USB input is on in tape mode and the tape is ready for the audio."""
    ready: bool = Param(description="the input is on usb audio and switched on in tape mode, and the tape is armed or recording as the message says")


class MasterEffectChoice(BaseModel):
    """Which effect the mixer's master effect page shows."""
    fx_type: FxType = Param(description="the effect named on the mixer's T3 page")


Asked = DeclinedElicitation | CancelledElicitation | None   # what a form yields besides an answer; None when no form was shown


def _can_ask(ctx: Context) -> bool:
    """True when the connected client can show the human a form (the MCP form elicitation capability)."""
    caps = ctx.client_capabilities
    el = caps.elicitation if caps is not None else None
    return el is not None and (el.form is not None or el.url is None)


def _refused(check: Callable[[], Any]) -> bool:
    """Whether the tool will refuse whatever the human answers: `check` finds problems, or raises. Then no form is shown, so that
    nobody arms a tape or changes modes for a call that cannot go ahead; the tool itself says what is wrong."""
    try:
        return bool(check())
    except Exception:
        return True


@dataclass
class Reel:
    """The Field's tape before a take."""
    by_hand: str | None = None      # why the human has to start the recording; None when the bridge can
    selected: int | None = None     # the selected track, when the Field tells


def _newer(firmware: str | None) -> bool:
    """Whether the Field has firmware 1.7.6 or later, from which on MIDI starts recordings and brings a saved sound back."""
    return tuple(int(n) for n in re.findall(r"\d+", firmware or "")[:3]) >= (1, 7, 6)


def _reel(cfg: Config) -> Reel:
    """Ask the Field how a take can get onto its tape. RuntimeError while something else plays on it."""
    try:
        cfg.check("transport")
    except PermissionError as e:
        return Reel(str(e))
    told = _ask_the_field(cfg, find_midi_output(), find_audio_input())
    if told.get("busy"):
        raise _busy()
    firmware = told.get("firmware")
    if not _newer(firmware):
        why = f"a recording can be started over MIDI from firmware 1.7.6 on, and this Field has {firmware}" if firmware else "the Field did not answer"
    elif not told.get("tempo_bpm"):
        why = "the Field sends no MIDI clock, and only that tells when its tape really runs: " + HUMAN_STEPS["sync_mode"]
    else:
        why = None
    return Reel(why, told.get("tape_track"))


def _other_track(reel: Reel, track: int | None) -> str | None:
    """What to say when the selected tape track is not the one a part is for."""
    if track is None or reel.selected in (None, track):
        return None
    return f"tape track {reel.selected} is selected, and this is for track {track}: press tape, then T{track}"


def _ask_for_tape(ctx: Context, bar: int, look: Callable[[], tuple[dict[str, Any], int | None]]) -> Elicit[TapeReady] | None:
    """The question before a take that goes to tape: to arm it, or, where the bridge records by itself, only to select the
    track, and only when another one is. `look` returns the part made ready, with its problems and its score, and the track it
    is for."""
    reel, track = Reel(), None

    def check():
        nonlocal reel, track
        ready, track = look()
        if ready["problems"]:
            return ready["problems"]
        reel = _reel(_cfg())                    # raises while the Field is busy, as the call itself will
        return not reel.by_hand and _tape_problems(_cfg(), ready["score"].seconds(), ready["score"].tempo, bar)
    if not _can_ask(ctx) or _refused(check):
        return None
    if reel.by_hand is None:
        other = _other_track(reel, track)
        return Elicit(f"{other[0].upper()}{other[1:]}. Confirm when it is selected, or decline to cancel the recording.", TapeReady) if other else None
    return Elicit("The part is ready to go onto the Field's tape. " + HUMAN_STEPS["arm_recording"]
                  + " Confirm once the track is armed, or decline to cancel the recording.", TapeReady)


def _tape_for_score(score: Score, track: int | None, bar: int, kind: str | None, slot: int | None, ctx: Context) -> Elicit[TapeReady] | None:
    return _ask_for_tape(ctx, bar, lambda: ({**_for_sound(_cfg(), score, kind, slot), "score": score}, track))


def _tape_for_drums(to_tape: bool, pattern: dict[str, Any], kit_slot: int | None, track: int | None, bar: int, ctx: Context) -> Elicit[TapeReady] | None:
    return _ask_for_tape(ctx, bar, lambda: (_ready_drums(_cfg(), pattern, kit_slot), track)) if to_tape else None


def _tape_for_part(to_tape: bool, arrangement: dict[str, Any], part: str, auto_transpose: bool, bar: int, ctx: Context) -> Elicit[TapeReady] | None:
    def look():
        cp = _compiled_part(arrangement, part)
        return _ready_part(_cfg(), cp, auto_transpose), cp.track
    return _ask_for_tape(ctx, bar, look) if to_tape else None


def _tape_for_words(to_tape: bool, slot: int | None, text: str | None, lines: list[dict[str, Any]] | None, chords: list[list[str | int]] | None, beats_per_chord: float,
                    tempo: float, voice: str | None, rate: int | None, send_clock: bool, min_beats: float | None, track: int | None, bar: int, ctx: Context) -> Elicit[TapeReady] | None:
    return _ask_for_tape(ctx, bar, lambda: (_ready_words(_cfg(), slot, text, lines, chords, beats_per_chord, tempo, voice, rate, send_clock, min_beats), track)) if to_tape else None


def _ask_input_ready(start: str, wav_path: str | None, text: str | None, voice: str | None, rate: int | None, bar: int, ctx: Context) -> Elicit[InputReady] | None:
    reel = Reel("the human starts it")

    def check():
        nonlocal reel
        seconds = _check_input(_cfg(), start, wav_path, text, voice, rate)
        if start == "record":
            reel = _reel(_cfg())                # raises while the Field is busy, as the call itself will
        return not seconds or not reel.by_hand and _tape_problems(_cfg(), seconds + 0.3, None, bar)
    if not _can_ask(ctx) or _refused(check):
        return None
    if start == "play":
        tail = " Hold shift and press record to arm the track, then confirm: the bridge presses play."
    elif reel.by_hand is None:
        tail = " Then confirm: the bridge winds the tape and starts the recording."
    else:
        tail = " Hold record and press play so the tape is recording, then confirm: the audio streams at once."
    return Elicit("Audio from the computer is ready for the tape. " + HUMAN_STEPS["input_to_tape"] + tail, InputReady)


def _ask_master_effect(fx_type: str | None, knobs: dict[str, float], ctx: Context) -> Elicit[MasterEffectChoice] | None:
    if fx_type or read_state().get("master_fx") or FX.by_position(knobs) or not _can_ask(ctx) or _refused(lambda: _cfg().check("master")):
        return None
    return Elicit("The bridge does not know which master effect is loaded. On the Field press the mixer key, then T3: "
                  "which effect does the page show?", MasterEffectChoice)


def _answer(outcome: Any) -> Any:
    """The form's answer model, or None when no form was shown."""
    return outcome.data if isinstance(outcome, AcceptedElicitation) else None


def _declined(outcome: Any, confirmed: str) -> str | None:
    """Why a tool must stop after its form: the human declined or cancelled it, or answered that the step is not done
    (`confirmed` names the form's boolean). None when the step can go ahead, including when no form was shown."""
    if isinstance(outcome, (DeclinedElicitation, CancelledElicitation)):
        word = {"decline": "declined", "cancel": "cancelled"}[outcome.action]
        return f"the human {word} the request; nothing was played"
    answer = _answer(outcome)
    if answer is not None and not getattr(answer, confirmed):
        return f"the human answered that the step is not done ({confirmed} = false); nothing was played"
    return None


TAPE_SECONDS = 360.0             # six minutes at normal speed
SAME_TEMPO = 0.3                 # BPM: as near as a score's tempo comes to the Field's without being meant to differ


def _tape_problems(cfg: Config, seconds: float, bpm: float | None, bar: int) -> list[str]:
    """Why a take of so many seconds at a tempo (None: whatever the Field's is) cannot go onto the tape from a bar on: the tape
    ends before the part does, or the Field is at another tempo, which only the human may change."""
    own = read_state()["tempo_bpm"]             # _reel has just read it off the clock
    bpm = bpm or own
    ends = (bar - 1) * 240.0 / bpm + seconds
    if ends > TAPE_SECONDS:
        return [f"from bar {bar} the part ends at {ends:.0f} s, and the tape at {TAPE_SECONDS:.0f} s"]
    if abs(own - bpm) >= SAME_TEMPO and not cfg.allows("tempo_change"):
        return [f"the Field is at {own:g} BPM and the part at {bpm:g}, so it would not follow the bars of the tape, and the tempo is reserved for the human: write it at {own:g}, or ask them to change it"]
    return []


def _before_tape(cfg: Config, outcome: Any, seconds: float, bpm: float | None, track: int | None, bar: int) -> tuple[Reel, int | None, dict[str, Any] | None]:
    """The tape before a take of so many seconds at a tempo, the track the take goes to as far as that is known, and what stops
    it, if anything does: the human declined, it cannot go there (_tape_problems), or another track than the part's is selected."""
    stop = _declined(outcome, "ready")
    if stop:
        return Reel(), track, {"aborted": stop}
    reel = _reel(cfg)
    if reel.by_hand:
        said = getattr(_answer(outcome), "track", None)
        return reel, int(said[1]) if said else track, None
    problems = _tape_problems(cfg, seconds, bpm, bar)
    if problems:
        return reel, track, {"problems": problems}
    other = _other_track(reel, track)
    if other:
        return reel, track, {"hint": other + ". Nothing was recorded"}
    return reel, track or reel.selected, None


_TRACK_NOT_SEEN = ("USB audio is set to stereo, which has all four tracks on one pair: the bridge could not see which track is selected, or whether it was free where the part went. "
                   "Set to 10 channels it shows both (human_steps usb_audio_mode)")


def _right_track(f: Field, track: int | None, job: Job | None) -> int | None:
    """Stop the tape and see which track is selected, which only shows while it stands; None where USB audio in stereo does not
    tell. RuntimeError when the part would end up on another track than its own."""
    f.wind()
    selected = f.selected_track()
    jobs_check(_cancel(job))
    if selected is None and track is not None:
        raise RuntimeError(f"nothing tells which track is selected, so the part might not get onto track {track}: set USB audio to 10 channels (human_steps usb_audio_mode), or leave out track. Nothing was recorded")
    other = _other_track(Reel(selected=selected), track)
    if other:
        raise RuntimeError(other + ". Nothing was recorded")
    return selected


def _free_place(f: Field, place: T.Place, track: int | None, layer: bool, job: Job | None) -> str | None:
    """Listen whether the track is free where a part is to go, and wind the tape there. RuntimeError, before anything is
    recorded, when the part would be added to an earlier take without anybody having asked for that. In stereo what plays there
    may be on another track, so it is no reason to refuse. Returns why the tape will not tell whether the part got onto it, or
    None when it will."""
    _stage(job, "looking at the tape")
    taken = not layer and T.taken(f, place, track, _cancel(job))
    jobs_check(_cancel(job))
    if taken and track is not None:
        raise RuntimeError(f"tape track {track} already plays something where the part begins (bar {place.bar + place.rest}), and a recording is added to that for good. Nothing was recorded: "
                           "take another place, have the human take the old one off first (human_steps tape_undo or tape_edit), or call again with layer=true to add to it")
    f.wind(place.bar)
    if layer:
        return "it was added to what may have been there before"
    return "something already played there, and USB audio in stereo has all tracks on one pair" if taken else None


@contextlib.contextmanager
def _on_tape(f: Field, reel: Reel, bar: int):
    """Around all that a call does with the tape: an error or a cancel says what it may leave there, which a second try would be
    added to. When nothing was recorded, the Field gets back the tempo it had, which is that of the takes on its tape."""
    f.armed, f.recording_since = bool(reel.by_hand), None
    own = read_state().get("tempo_bpm")
    try:
        yield
    except Exception as e:
        f.cc("tape_stop", 127)
        cancelled, said = isinstance(e, Cancelled), []
        if f.recording_since is None:
            if own and read_state()["tempo_bpm"] != own:
                f.cc("tempo", tempo_cc_value(own))
            if cancelled:
                said.append("Nothing was recorded")
        elif reel.by_hand:
            said.append("The human had set the tape to record, so what was played up to here may be on it: have them look before they undo anything (human_steps tape_undo)")
        else:
            seconds = math.ceil(time.perf_counter() - f.recording_since)
            said.append(f"Up to {seconds} s of the part are on the tape from bar {bar} on: have the human undo that (human_steps tape_undo) before you record there again")
        if own and (now := read_state()["tempo_bpm"]) != own:           # part of it was recorded, or MIDI does not reach the old one
            said.append(f"The Field was at {own:g} BPM and is at {now:g} now")
        if not said:
            raise
        raise (Cancelled if cancelled else RuntimeError)(". ".join(["cancelled" if cancelled else str(e), *said])) from e


def _found_on_tape(f: Field, job: Job | None, take: Recording, start: int, place: T.Place, over: str | None, pair: tuple[int, int] | None = None) -> dict[str, Any]:
    """Whether a part that was recorded is on the tape. It is recorded whatever comes out here, so nothing may hide that. `over`
    says why the tape does not tell, if it does not."""
    if over:
        return {"found": None, "hint": f"{over}, so what the tape plays does not tell: ask the human to listen"}
    _stage(job, "listening to the tape")
    try:
        return T.check_take(f, take, start, place, pair)
    except Exception as e:
        return {"found": None, "hint": f"the tape could not be played back to look ({e}). The part was recorded: ask the human to listen before you record it again"}


@mcp.tool(annotations=RO)
def list_engines() -> dict[str, Any]:
    """Synth engines, effects and LFOs with what each of the four encoders does. to_start_from names the sounds of the library by engine, any of which author_synth_preset can make another from; can_be_set_up says which effects and LFOs it can give a sound."""
    by_engine: dict[str, list[str]] = {}
    for card in LB.in_library(LB.load(HOME), "synth"):
        by_engine.setdefault(card["engine"], []).append(card["id"])
    return {**knowledge.engines_catalog(), "to_start_from": dict(sorted(by_engine.items())), "can_be_set_up": {block: list(types) for block, types in P.START.items()}}


@mcp.tool(annotations=RO)
def list_sessions() -> list[str]:
    """Sessions on disk. A session holds takes, seeds, samples (cuts from sample_from_take) and backups."""
    return _list_sessions()


@mcp.tool(annotations=SETS)
def use_session(name: str) -> dict[str, Any]:
    """Switch to (or create) a session by name."""
    with change_config() as cfg:
        cfg.current_session = name
    return {"session": name, "dir": _sess_dir(cfg)}


@mcp.tool(annotations=SETS)
def set_constraints(changes: Annotated[dict[str, Any], Param(description="constraint name to its tighter value; the names are listed in the tool description")]) -> dict[str, Any]:
    """Tighten the constraints (never loosen them; the human loosens via the CLI). Keys: key ("D minor"), tempo, tempo_range [lo, hi], max_polyphony, max_take_seconds, allowed_slots ["synth 1", "drum 2"], allow_sound_select, allow_sound_design, allow_master, allow_mixer, allow_transport, allow_tempo_change, allowed_cc_params, notes."""
    with change_config() as cfg:
        changed = cfg.constraints.tighten(changes)
    return {"changed": changed, "constraints": cfg.constraints.__dict__, "mode": cfg.mode}


# ------------------------------------------------------------------ sounds

def _about(known: dict[str, Any], card: dict[str, Any]) -> dict[str, Any]:
    """What it takes to choose a sound, and nothing else: the human's words first."""
    file, check, fx = card["file"], card.get("check"), card["file"].get("fx") or {}
    heard = _heard(card["heard"]) if card.get("heard") else {}
    out = {"human": LB.newest(card, "said"), "human_of_another_version": None if card.get("said") else next((words for v in LB.versions(known, card) if (words := LB.newest(v, "said"))), None),
           "a_model_heard": f"{heard['family']}, {', '.join(heard['character'])}, like {heard['resembles']}; for {', '.join(heard['good_for'])}" if heard.get("believe_it") == ONE_OPINION else None,
           "measured": SC.facts(check) if check else None, "agents_noted": LB.newest(card, "noted"), "play_mode": file.get("play_mode") if file.get("play_mode") != "poly" and not check else None,
           "effect": fx["type"] + ("" if fx["on"] else " (off)") if fx.get("type") else None}
    km = _map_of(known, card) if card["kind"] == "drum" else None
    if km:
        heard = _heard_kit(km)
        out.update({"keys": _roles(km), "a_model_heard": heard["kit"] if heard.get("believe_it") == ONE_OPINION else None})
    return {k: v for k, v in out.items() if v is not None}


def _row(known: dict[str, Any], place: str) -> dict[str, Any]:
    """One slot in the table of all sounds."""
    card, there = LB.card_in(known, place)
    if card is None:
        return {"sound": None, "hint": there.get("error") or "empty, or not read yet: soundcheck() reads what the slots hold"}
    about = _about(known, card)
    if "measured" not in about and card["kind"] == "synth" or "keys" not in about and card["kind"] == "drum":
        about["not_heard_yet"] = f"soundcheck([\"{place}\"]) listens to it"
    own = (read_state().get("owed") or {}).get(place)
    row = {"sound": card["id"] or card["name"], "engine": card["engine"], **_variant(known, card), "read": there["at"][:16], "turned_since": _turned(place), **about,
           "borrowed": own and f"it is lent to a soundcheck or a sound_search. When none is running, the bridge was cut short: load_sounds({{\"{place}\": \"{own}\"}}) puts its own sound back"}
    return {k: v for k, v in row.items() if v is not None}


def _variant(known: dict[str, Any], card: dict[str, Any]) -> dict[str, Any]:
    """Of which sound of the library this is a variant, and what is different, {} when it is one itself."""
    if card["id"]:
        return {}
    root, differs = LB.origin_of(known, card), card.get("changes") or []
    return {"variant_of": root["id"], "changed": differs if len(differs) <= 6 else f"{len(differs)} settings", "keep_it": "keep_sound puts it into the library under a name of its own"} if root is not card \
        else {"not_in_library": "soundcheck() fetches it"}


def _page(known: dict[str, Any], card: dict[str, Any], place: str | None) -> dict[str, Any]:
    """Everything the bridge knows about one sound."""
    file, check = card["file"], card.get("check")
    out: dict[str, Any] = {"sound": card["id"] or card["name"], "engine": card["engine"], **_variant(known, card), "in_slots": LB.slots_of(known, card), "came_from": card.get("origin"),
                           "turned_since": _turned(place) if place else None, "human": card.get("said"), "agents_noted": card.get("noted")}
    if check:
        out["how_to_write"] = SC.rules(check)
        out["measured"] = {k: v for k, v in check.items() if k not in ("print", "slot")}
        out["recording"] = f"check-{card['key']}"
    if card.get("heard"):
        out["a_model_heard"] = _heard(card["heard"])
    fx = file["fx"]
    out["file"] = {k: v for k, v in file.items() if k not in ("knobs", "adsr", "fx")}
    out["effect"] = {**fx, **_positions(fx), "character": FX.EFFECTS.get(fx["type"], {}).get("character")}
    if card["kind"] == "drum":
        out["kit"] = _kit_page(_map_of(known, card))
    out["other_versions"] = [{"sound": LB.called(v), "in_slots": LB.slots_of(known, v), "human": LB.newest(v, "said")} for v in LB.versions(known, card)]
    return {k: v for k, v in out.items() if v not in (None, [], {})}


def _positions(fx: dict[str, Any]) -> dict[str, Any]:
    """Where each knob of an effect stands, as a fraction of the way it goes. A file's numbers are not the 0-127 of a message
    times 258: every knob has its own two ends (presets.RANGES, measured), and a delay's first goes from 1024 to 11264."""
    ends = P.RANGES["fx"].get(fx.get("type"))
    if not ends:
        return {"units": "knobs are the file's own values; how far this effect's knobs go has not been measured"}
    at = {name: round(min(1.0, max(0.0, (value - lo) / (hi - lo))), 2) for (name, value), (lo, hi) in zip(fx["knobs"].items(), ends)}
    return {"positions": at, "units": "knobs are the file's own values, and every knob has its own two ends. positions says how far along each stands, 0 to 1: what fx_knobs of "
                                      "author_synth_preset takes, and times 127 about what set_effect takes (the ends were measured, the way between them was not)"}


def _kit_page(km: KT.KitMap | None) -> dict[str, Any]:
    """What is known of every key of a kit, {} when it was never listened to."""
    if km is None:
        return {}
    recording = {"recording": f"check-{km.stem}"} if os.path.exists(LB.audio(HOME, km.stem)) else {}
    keys = {str(m): {"field_name": k.field_name, "label": k.label, "notes": k.notes, "source": k.source, **({"a_model_heard": f"{h['label']}: {h['words']}"} if (h := k.extra.get("heard")) else {}),
                     **({"agents_noted": k.extra["pilot"]} if k.extra.get("pilot") else {})}
            for m, k in sorted(km.keys.items())}
    heard = _heard_kit(km)
    return {**({"a_model_heard": heard} if heard else {}), "roles": km.roles, "keys": keys, **recording}


def _turned(place: str) -> str | None:
    """What the bridge has turned on the sound in a slot since that was read or loaded, in words."""
    knobs = (read_state().get("turned") or {}).get(place)
    if not knobs:
        return None
    said = ["everything, by randomizing it"] if knobs.get("randomized") else []
    said += [f"{name} to {n}" for name, n in knobs.items() if name != "randomized"]
    return ", ".join(said) or None


def _split(place: str) -> tuple[str, int]:
    kind, slot = place.split()
    return kind, int(slot)


def _place(slot: str) -> str:
    """A slot as the tools are told it, "synth 3", in the one way it is written."""
    place = " ".join(slot.lower().split())
    if place not in LB.places():
        raise ValueError(f"{slot!r} is no sound slot; name them like \"synth 3\" or \"drum 2\"")
    return place


def _which(known: dict[str, Any], sound: str, kind: str | None = None) -> tuple[dict[str, Any], str | None]:
    """The card of a sound named by its slot ("synth 3") or by what it is called, and the slot in the first case."""
    place = " ".join(sound.lower().split())
    if place not in LB.places():
        return LB.find(known, sound, kind), None
    card = LB.card_in(known, place)[0]
    if card is None:
        raise ValueError(f"nobody has read yet what {place} holds: soundcheck([\"{place}\"]) does")
    return card, place


SHOWN = 25          # sounds a search describes in full


@mcp.tool(annotations=RO)
def sounds(name: Annotated[str | None, Param(description='everything about one sound: its slot like "synth 3", or its name in the library')] = None,
           find: Annotated[str | None, Param(description='search the library: words for the sound, an engine, an effect, like "warm bass" or "dimension"')] = None, kind: Kind | None = None) -> dict[str, Any]:
    """The sounds there are, to choose from. Without a name or words: what each slot holds, and the library, which is every sound load_sounds can put into any slot, in one line each. With find: the sounds of the library that the words fit, with all it takes to choose. With name: everything about that sound: how to write for it, what was measured and heard, and for a kit every key by name (a pattern for its slot finds them by itself). What the human said comes first and outranks the rest; then come the words of a model that listened, and what a soundcheck measured (chords or one note at a time, how fast it speaks, how long it rings, where on the keyboard it is good). A sound of the library that nobody has listened to is known by its name and engine only: soundcheck(sounds=[...]) listens to it. read says when a slot was last read off the Field; the human may have loaded another sound since, which soundcheck() finds out."""
    known = LB.load(HOME)
    if name:
        card, place = _which(known, name, kind)
        return _page(known, card, place)
    if find:
        said_of = {c["key"]: _about(known, c) for c in LB.in_library(known, kind)}
        hits, found = LB.matching(known, find, said_of, kind), {}
        for c in hits[:SHOWN]:
            found.setdefault(c["kind"], {})[c["id"]] = {"engine": c["engine"], "in_slots": LB.slots_of(known, c), **said_of[c["key"]]}
        return {"found": found, **({"more": f"{len(hits) - SHOWN} others: use more words, or kind"} if len(hits) > SHOWN else {}), **({} if hits else {"hint": "nothing in the library is described so. sounds() lists it all"})}

    def line(card: dict[str, Any]) -> str:
        about = _about(known, card)
        words = [w for w in (about.get("human"), about.get("human_of_another_version"), about.get("a_model_heard"), about.get("measured")) if w][:1] or ["nobody has listened to it yet"]
        return f"{card['engine']}: {words[0]}"
    cards = LB.in_library(known, kind)
    out = {"slots": {place: _row(known, place) for place in LB.places(kind)},
           "library": {k: lines for k in LB.KINDS if (lines := {c["id"]: line(c) for c in cards if c["kind"] == k and not c.get("aside")})},
           "set_aside": {c["id"]: f"{c['name']} as it was {c['origin']}" for c in cards if c.get("aside")},
           "files_that_cannot_be_read": {f: about["error"] for f, about in known["files"].items() if "error" in about}}
    return {k: v for k, v in out.items() if v}


@mcp.tool(annotations=RW)
def describe_sound(sound: Annotated[str, Param(description='its slot like "synth 3", or its name in the library')], words: str,
                   by_human: Annotated[bool, Param(description="false for your own impression, which is shown as yours")] = True, kind: Kind | None = None) -> dict[str, Any]:
    """Keep words about a sound: what the human said, as they said it, or with by_human=false what you noticed. They stay with the sound, whatever slot it is in, and the human's come before everything else that is known of it."""
    with OWN_FILES:
        known = LB.load(HOME)
        card, place = _which(known, sound, kind)
        LB.say(card, words, by_human)
        LB.save(HOME, known)
    return {"sound": LB.called(card), **_about(known, card), **({"note": f"these words go with the sound as it is in {place} now; keep_sound gives it a name of its own"} if not card["id"] else {})}


@mcp.tool(annotations=OVERWRITES)
def load_sounds(sounds: Annotated[dict[str, str], Param(description='slot to sound, like {"synth 3": "low end", "drum 2": "vinyl"}: up to all sixteen at once')], wait: bool | None = None) -> dict[str, Any]:
    """Put sounds of the library into slots of the Field, with nobody at the device: this is how a song gets the sounds it needs. sounds() lists the library. The Field shows its connect screen for some seconds and is silent; then the new sounds are there under their names, and are read back to make sure. What a slot held before is in the library first, also with every knob the human had turned, so loading `before` undoes it. Load what a song needs in one call before its first take, not in the middle. Slots the human keeps are refused."""
    cfg, known = _cfg(), LB.load(HOME)
    wanted: dict[str, dict[str, Any]] = {}
    for slot, name in sounds.items():
        place = _place(slot)
        cfg.check_slot(*_split(place), "sound_design")
        wanted[place] = LB.find(known, name, _split(place)[0])
    if not wanted:
        raise ValueError("name at least one slot and the sound for it")

    def work(job):
        done = _load_sounds(cfg, job, wanted)
        for place in (read_state().get("owed") or {}).keys() & wanted.keys():
            _owe(place, None)
        LB.tidy(HOME, [there["before"] for there in done["loaded"].values()])
        return done
    return _run_or_job("load_sounds", "load", 9.0 + sum(4.5 if p.startswith("drum") else 2.0 for p in wanted), wait, work)


def _load_sounds(cfg: Config, job: Job | None, wanted: dict[str, dict[str, Any]], aside: bool = True, lent: bool = False) -> dict[str, Any]:
    """Put sounds into slots, as many in one visit as it allows, and read back what the slots hold then. aside=False when what they
    held is not worth keeping, `lent` when they are to get that back."""
    before: dict[str, str | None] = {}
    left = list(wanted)
    try:
        while left:
            jobs_check(_cancel(job))
            _stage(job, f"loading, {len(left)} to go")
            with _files(cfg, job) as files, OWN_FILES:
                known = LB.load(HOME)
                now, left = LB.make_room(HOME, known, files, left, wanted, aside)
                LB.save(HOME, known)                # what they held is safe before anything is replaced
                before.update(now)
                for place in now if lent else ():
                    _owe(place, now[place])
                for place in now:
                    LB.put(HOME, known, files, place, wanted[place])
                    LB.save(HOME, known)
        _stage(job, "reading back")
        known = _read_slots(cfg, job, list(wanted), fetch=False)
    except (OSError, RuntimeError, ValueError, Cancelled) as e:
        if before:
            raise type(e)(f"{e} Some of the slots may have their new sounds already. What they held is in the library: {before}") from e
        raise
    out: dict[str, Any] = {}
    for place, card in wanted.items():
        there, about = LB.card_in(known, place)
        if there and there["key"] == card["key"]:
            out[place] = {"now": card["id"], "before": before[place]}
        else:
            why = about.get("error") or "the slot is empty" if not there else "the Field plays it as a plain sample, which it does when a setting is beyond what it knows" if there["engine"] != card["engine"] else f"the slot holds {LB.called(there)}"
            out[place] = {"wanted": card["id"], "before": before[place], "problem": f"the Field did not take it as it is: {why}"}
    return {"loaded": out, "next": "soundcheck() listens to the ones nobody has listened to, select_sound and set_parameters shape them, and load_sounds with `before` undoes this"}


@mcp.tool(annotations=RW)
def keep_sound(slot: Annotated[str, Param(description='like "synth 5"')], name: str, words: Annotated[str | None, Param(description="what the human said of it")] = None) -> dict[str, Any]:
    """Save the sound in a slot as it is right now into the library, under a name: after set_parameters or randomize_sound made something worth keeping, or when the human has shaped a sound at the device. Every knob, the envelope, the effect and the LFO are in it, whoever turned them. Takes about four seconds, in which the Field is silent. The slot itself stays as it is; load_sounds puts the kept sound into any slot, there too, where revert_sound then comes back to it."""
    cfg, place = _cfg(), _place(slot)
    cfg.check_slot(*_split(place))
    with _files(cfg) as files, OWN_FILES:
        known = LB.load(HOME)
        LB.look(HOME, known, files, [place], fetch=False)
        card, there = LB.card_in(known, place)
        if card is None:
            raise ValueError(f"{place} is empty")
        was = card["id"]
        if not was:
            card = LB.add(HOME, known, files.read(LB.entry_in(files, place).path), name, f"kept from {place}", card)
        if words:
            LB.say(card, words, True)
        LB.save(HOME, known)
    update_state(turned={place: {}})
    return {"kept": not was, "sound": card["id"], "engine": card["engine"], **_about(known, card), **({"message": f"{place} holds {was} just as the library has it"} if was else {"next": f"load_sounds({{\"{place}\": \"{card['id']}\"}}) makes it the slot's own sound"})}


@mcp.tool(annotations=OVERWRITES)
def remove_sound(name: str, kind: Kind | None = None) -> dict[str, Any]:
    """Take a sound that the bridge has made or kept (keep_sound, sound_search, the author tools, what load_sounds set aside) out of the library; its file goes into the folder "removed". What came from the Field or from the human stays, and what the human has said something about: they can take the file away themselves."""
    _cfg().check("sound_design")
    with OWN_FILES:
        known = LB.load(HOME)
        card = LB.find(known, name, kind)
        if not LB.made_here(card) or card.get("said"):
            raise PermissionError(f"{card['id']} is {'described by the human' if LB.made_here(card) else 'not of the bridge\'s making (' + str(card.get('origin')) + ')'}: the human can take the file away, {LB.file_of(HOME, card)}")
        removed, to = card["id"], LB.remove(HOME, known, card)
        LB.save(HOME, known)
    return {"removed": removed, "kept_as": to}


@mcp.tool(annotations=SETS)
def select_sound(kind: Kind, slot: Slot) -> dict[str, Any]:
    """Select a sound slot: kind synth or drum, slot 1-8 (program change). Knobs turned over MIDI stay as they are on a slot (selecting it does not reload the saved preset) until revert_sound."""
    cfg = _cfg(); cfg.check_slot(kind, slot)
    with _device(cfg) as f:
        _load(f, kind, slot)
    return {"loaded": f"{kind} {slot}", **_row(LB.load(HOME), f"{kind} {slot}")}


@mcp.tool(annotations=SETS)
def set_parameters(values: dict[str, CCValue]) -> dict[str, Any]:
    """Turn encoders of the loaded sound by name, value 0-127. Names: engine1-4, attack, decay, sustain, release, fx1-4, lfo1-4, midi_lfo1-4 (the four inputs of an LFO of the midi type), tape_rec_level (the level a part goes onto the tape with), metronome (the click's level), or a CC number. An LFO's amount, lfo2, is at rest at 64 and not at 0 on a tremolo, element or value LFO (get_guide("effects")); on a drum kit the names mean other things (get_guide("sounds")). octave is a step, not a value: each call with 64 or more goes one octave up and each below 64 one down, and nothing reads back where it stands. The Field keeps these until revert_sound (a program change does not reload the preset); sounds() shows what the bridge has turned, and keep_sound saves the result."""
    cfg = _cfg()
    for k in values:
        group = cc_group(k)
        if cc_number(k) == CC["tempo"]:
            raise ValueError("use set_tempo for the tempo; it applies the session's tempo rules")
        if group == "sound_select":
            raise ValueError("use select_sound to change the mode or the slot")
        if group == "mixer":
            raise ValueError("use set_mixer for track volume, pan and mute")
        if group == "master":
            raise ValueError("use set_master for the master bus: its effect, left, right, drive, release and EQ")
        if group == "playing":
            raise ValueError("the pedal belongs to a score (its sustain spans), and panic lets go of every note")
        refusal = cc_refusal(k, cfg)
        if refusal:
            raise PermissionError(f"guided mode: {k} {refusal}")
    with _device(cfg) as f:
        for k, v in values.items():
            f.cc(k, int(v))
    return {"set": values}


@mcp.tool(annotations=OVERWRITES)
def randomize_sound() -> str:
    """Randomize the loaded patch (CC 62), like shift + drop on the device. Follow with audition to hear what you got, and with keep_sound when it is worth keeping. revert_sound brings the saved preset back, from firmware 1.7.6 on; before that load_sounds does. What the human turned and did not save is lost either way, so do not randomize a sound they set up unless they asked for it."""
    cfg = _cfg(); cfg.check("sound_design")
    with _device(cfg) as f:
        f.cc("randomize", 127)
    return "randomized the active patch; keep_sound saves it, revert_sound brings the saved preset back"


@mcp.tool(annotations=OVERWRITES)
def revert_sound() -> dict[str, Any]:
    """Bring the loaded sound back to its saved preset (CC 63): every knob, the envelope and the effect, also after randomize_sound, whoever turned them. What the human turned by hand and did not save as a snapshot is lost with it. This takes firmware 1.7.6; before that only the human can do it (human_steps revert_preset)."""
    cfg = _cfg(); cfg.check("sound_design")
    with _device(cfg) as f:
        firmware = f.ask()["firmware"]
        if not _newer(firmware):
            return {"reverted": False, "message": f"firmware {firmware or 'unknown'} does not do this over MIDI. Ask the human: " + human_steps("revert_preset")}
        f.cc("reset", 127)
        time.sleep(0.2)
    return {"reverted": True, "note": "all of it is as it was saved"}


@mcp.tool(annotations=RW)
def audition(pitches: list[str | int] = ["C4"], seconds: Seconds = 1.5, velocity: Velocity = 100, kind: Kind | None = None, slot: Slot | None = None) -> dict[str, Any]:
    """Play a note or chord on the loaded sound (or on kind and slot) while recording, and return level, brightness, attack and release measurements plus an id for view_spectrogram, hear_take and measure_take (the audition is saved as a take of kind audition). notes_heard is how far each pitch stands out in dB: 8 or more is heard, null means a louder note a semitone away hides it. Pitches are note names (C4 = 60) or MIDI numbers; on a drum kit they are a kit's roles (BD, SN ...) or the names on the Field's screen (F2 is the lowest key)."""
    return _run_or_job("audition", "audition", seconds + 3.0, True, lambda job: _audition(_cfg(), job, pitches, seconds, velocity, kind, slot))


SEQUENCER_ON = ("a sequencer is switched on, so what sounded was its notes and not the ones that were sent: ask the human to press the sequencer key "
                "once, which switches it off, then try again")


def _played_by_itself(ear: Any) -> bool:
    """Whether the Field sent notes while single ones were played to it, as only a running sequencer (or somebody at the keys) does."""
    return ear is not None and any(m.type == "note_on" for _, m in ear.heard())


def _ring(seconds: float) -> float:
    """How long to keep recording after a key held for `seconds` is let go."""
    return min(3.0, max(1.0, seconds))


def _audition(cfg: Config, job: Job | None, pitches: list[str | int], seconds: float, velocity: int, kind: str | None, slot: int | None) -> dict[str, Any]:
    if (kind is None) != (slot is None):
        raise ValueError("kind and slot go together: give both to audition a slot, or neither for the loaded sound")
    if slot is not None:
        cfg.check_slot(kind, slot)
    loaded = read_state()
    sound = kind or loaded.get("mode")
    notes = _keys(sound, slot or loaded.get("drum_slot"), pitches)
    with _device(cfg, job) as f:
        if slot is not None:
            _load(f, kind, slot)
        with listening(f) as ear, f.recorder() as rec:
            time.sleep(0.3)
            if ear:
                ear.wait()                  # there is one strike only, so what it sets off must not be missed
            on, off = strike(f, rec, notes, velocity, seconds, _ring(seconds), cancel=_cancel(job))
        warning = {"warning": SEQUENCER_ON} if _played_by_itself(ear) else {}
    r = rec.stop()
    if r.live_pair is None:
        return {"heard": False, "hint": SILENT}
    sr, body = r.samplerate, r.mono[on:off]
    onset = an.onset_sample(r.mono, sr, start=max(0, on - int(0.02 * sr)))
    m = SO.measure(r.pair(), sr, on, off, notes[0])
    bright = an.brightness(body, sr)
    pitched = sound != "drum" and len(body) > 4096              # a drum's sound has nothing to do with its key's pitch
    prominence = an.note_prominence(body[int(0.1 * sr):], sr, notes, covered=None) if pitched else {}
    analysis = {
        "live_usb_channels": list(r.live_pair), "peak_db": round(an.peak_db(r.pair()[on:off]), 1), "rms_db": round(an.rms_db(r.pair()[on:off]), 1),
        "brightness_hz": {k: bright[k] for k in ("median", "start", "end")},
        "attack_to_peak_ms": m.attack_ms, "release_to_minus40db_ms": m.release_ms, "latency_ms": None if onset is None else round((onset - on) / sr * 1000.0, 1),
        "notes_heard": {midi_to_name(n): None if v is None else round(v, 1) for n, v in prominence.items()} if pitched else None,
    }
    kept = _keep_take(cfg, r, new_id("aud"), {"kind": "audition", "pitches": [_key_label(sound, n) for n in notes], "velocity": velocity,
                                              "slot": f"{kind} {slot}" if slot is not None else None, "analysis": analysis})
    return {"heard": True, "id": kept["take_id"], **analysis, "wav": kept["wav"], **warning}


# ------------------------------------------------------------------ soundcheck

def _checked(place: str) -> dict[str, Any] | None:
    """The card of the sound in a slot, when it has had a soundcheck."""
    card = LB.card_in(LB.load(HOME), place)[0]
    return card if card and card.get("check") else None


def _played(score: Score) -> list[tuple[float, float, int, int]]:
    return [(n.start, n.duration, n.midi, n.velocity) for n in score.notes]


def _fit(score: Score, sound: tuple[str, int | None] | None = None) -> list[str]:
    """What in a score will not work on the sound it is for (the loaded one unless another is named), by its soundcheck. These are
    warnings: the human's word about the sound goes with them, and their ear decides."""
    state = read_state()
    kind, slot = sound or (state.get("mode"), state.get("synth_slot"))
    card = _checked(f"synth {slot}") if kind == "synth" else None
    turned = card and _turned(f"synth {slot}")
    if turned:
        return [f"the bridge has turned {turned} on this sound since it was checked, so that does not tell any more what fits it: listen with audition, or soundcheck it again"]
    warnings = SC.fit(_played(score), card["check"], score.tempo) if card else []
    said = LB.newest(card, "said") if warnings else None
    return [*warnings, f"the human said of this sound: {said}"] if said else warnings


def _slots_to_check(cfg: Config, slots: list[str] | None) -> list[str]:
    """The slots a soundcheck goes to, as "synth 3": the ones named, all eight of a kind for "synth" or "drum", or all sixteen.
    Of those that were not named one by one, the ones the human keeps for themselves are left out."""
    if not cfg.allows("sound_select"):
        raise PermissionError("guided mode: selecting sounds is reserved for the human, so none can be auditioned. Choose from sounds(), and ask them what they have loaded")
    out: list[str] = []
    for asked in [" ".join(s.lower().split()) for s in slots or ("synth", "drum")]:
        if asked in ("synth", "drum"):
            out += [p for p in LB.places(asked) if cfg.allows_slot(p)]
        elif asked in LB.places():
            cfg.check_slot(*_split(asked))
            out.append(asked)
        else:
            raise ValueError(f"{asked!r} is no sound slot; name them like \"synth 3\" or \"drum 2\", or \"synth\" for all eight")
    if not out:
        raise PermissionError(f"guided mode: none of these is in allowed_slots {cfg.constraints.allowed_slots}")
    return list(dict.fromkeys(out))


def _centre(card: dict[str, Any] | None) -> int:
    """The note a sound is judged at: C4, or for a sampler the one that plays its sample as it was recorded."""
    root = (card or {}).get("file", {}).get("root")
    return pitch_to_midi(root) if root else 60


def _no_sound(take: SC.Take) -> dict[str, Any] | None:
    """Why what was played for a soundcheck tells nothing of the sound, if that is so."""
    return {"hint": SEQUENCER_ON} if take.by_itself else {"hint": SILENT} if take.recording.live_pair is None else None


def _learnt(known: dict[str, Any], card: dict[str, Any]) -> bool:
    """Whether a sound has had its soundcheck: a synth sound is measured then, a kit has a map of what its keys sound like."""
    return bool(card.get("check")) if card["kind"] == "synth" else _map_of(known, card) is not None and os.path.exists(_recording(known, card))


def _listened(cfg: Config, f: Field, place: str, job: Job | None) -> dict[str, Any]:
    """Play the whole test on the sound in a slot, which has just been read, and keep what it shows with the sound."""
    kind, slot = _split(place)
    try:
        card = LB.card_in(LB.load(HOME), place)[0]
        if card["engine"] == "vocoder":
            return {"hint": f"a vocoder makes no sound without a voice: speak_through_vocoder(text, slot={slot}) plays it"}
        _load(f, kind, slot)
        return _check_kit(cfg, f, card, slot, job) if kind == "drum" else _check_synth(f, card, place, job)
    except (ValueError, OSError, RuntimeError) as e:            # the others have been played, or still can be
        return {"error": str(e)}


def _check_synth(f: Field, card: dict[str, Any], place: str, job: Job | None) -> dict[str, Any]:
    centre, first = _centre(card), not card.get("check")
    take = SC.play(f, SC.synth_steps(centre, [centre + n for n in (-12, -7, 7, 12)]) if centre != 60 else SC.synth_steps(), _cancel(job))
    if _no_sound(take):
        return _no_sound(take)
    check = {"at": LB.when(), "slot": place, "centre": midi_to_name(centre), **SC.measure(take)}
    with OWN_FILES:
        known = LB.load(HOME)
        card = known["cards"][card["key"]]
        card["check"] = check
        root = LB.origin_of(known, card)
        if root is not card and root.get("heard") and root.get("check") and SC.sound_alike(root["check"], check):
            card.setdefault("heard", root["heard"])         # the knobs were turned a little: what a model said of it still holds
        LB.save(HOME, known)
    take.recording.save(LB.audio(HOME, card["key"]))
    return {"tested": "for the first time" if first else "again"}


def _kit_of(take: SC.Take, clip_dir: str, slot: int) -> KT.KitMap:
    """The map of the keys that were played, from the clips they are cut into."""
    import soundfile as sf
    r = take.recording
    for step in take.steps:
        start = take.at[step.name]
        sf.write(os.path.join(clip_dir, f"{step.keys[0]}_{step.name}.wav"), r.pair()[start: start + int(0.7 * r.samplerate)], r.samplerate, subtype="FLOAT")
    return KT.kit_map_from_clips(clip_dir, slot=slot)


def _check_kit(cfg: Config, f: Field, card: dict[str, Any], slot: int, job: Job | None) -> dict[str, Any]:
    """Play the 24 keys of a kit, cut the recording into clips, and make a map of what they sound like."""
    clip_dir = os.path.join(_sess_dir(cfg), "kits", f"drum-{slot}")
    take = SC.play(f, SC.kit_steps(), _cancel(job))
    if _no_sound(take):
        return _no_sound(take)
    os.makedirs(clip_dir, exist_ok=True)
    for old in [c for c in os.listdir(clip_dir) if re.match(r"\d+_.*\.wav$", c)]:                     # the clips of an earlier run
        os.remove(os.path.join(clip_dir, old))
    heard = _kit_of(take, clip_dir, slot)
    with OWN_FILES:
        heard.kit_name, heard.sound = LB.called(card), card["key"]
        km = KT.load_kit_map_file(KT.save_kit_map(HOME, slot, heard))
    take.recording.save(LB.audio(HOME, km.stem))
    return {"tested": "all 24 keys", "keys": km.describe()}


def _roles(km: KT.KitMap) -> dict[str, str]:
    return {role: field_key_name(midi) for role, midi in km.roles.items()}


def _outcome(answer: concurrent.futures.Future, job: Job | None) -> Any:
    """What a helper thread comes back with. Only the thread of the call itself learns that the client has cancelled it, so that goes on asking."""
    while not answer.done():
        if (cancel := _cancel(job)) is not None:
            cancel.is_set()
        concurrent.futures.wait([answer], timeout=0.2)
    return answer.result()


def _ask_model(cfg: Config, job: Job | None, wav: str, question: HE.Question, model: str | None) -> dict[str, Any]:
    """Let one of Google's models listen to the recording of a soundcheck, and return its review."""
    from pathlib import Path
    return LI.listen(HOME, wav, Path(_sess_dir(cfg)) / "reviews", seconds=30.0, cancel=_cancel(job),
                     progress=lambda text: _stage(job, text), backend="gemini", model=model, system=question.system, schema=question.schema)


ONE_OPINION = "as one opinion"


def _recording(known: dict[str, Any], card: dict[str, Any]) -> str:
    """The recording of the last whole test of a sound."""
    km = _map_of(known, card) if card["kind"] == "drum" else None
    return LB.audio(HOME, km.stem if km else card["key"])


def _undescribed(known: dict[str, Any], card: dict[str, Any]) -> bool:
    """Whether a model has still to say what a sound is like that has had its soundcheck."""
    question, on = (HE.KIT, _map_of(known, card).extra) if card["kind"] == "drum" else (HE.SOUND, card)
    return on.get("heard", {}).get("question") != question.name


def _hear(cfg: Config, job: Job | None, key: str, model: str | None) -> dict[str, Any]:
    """Ask a model about a sound that has had its soundcheck, and keep its answer with the sound, apart from what was measured and
    with how it did on the questions the measurements answer too."""
    known = LB.load(HOME)
    card = known["cards"][key]
    kit = _map_of(known, card) if card["kind"] == "drum" else None
    review = _ask_model(cfg, job, _recording(known, card), HE.KIT if kit else HE.SOUND, model)
    cost = {"usd": (review.get("estimated_cost") or {}).get("usd"), "report": review["report"]}
    if not review.get("answer"):
        return {"answer": None, "why": review["assessment"], **cost}
    by = {"at": LB.when(), "model": review["model_id"]}
    if kit:
        return {**_name_keys(kit, review["answer"], by), **cost}
    heard = {**by, "question": HE.SOUND.name, "answer": {k: list(dict.fromkeys(v)) if isinstance(v, list) else v for k, v in review["answer"].items() if k != "controls"},
             "controls": HE.sound_controls(review["answer"], card["check"]), **cost}
    with OWN_FILES:
        known = LB.load(HOME)
        if key in known["cards"]:               # a variant is gone when its slot has got another sound meanwhile
            known["cards"][key]["heard"] = heard
            LB.save(HOME, known)
    return {**_heard(heard), **cost}


def _name_keys(km: KT.KitMap, answer: dict[str, Any], by: dict[str, Any]) -> dict[str, Any]:
    """Keep a model's words with each key of a kit. The names of a model that has passed our test on kits take the place of the
    classifier's; the human's stay."""
    controls = HE.kit_controls(answer, km.brightness())
    km.extra["heard"] = {**by, "question": HE.KIT.name, "kit": answer["kit"], "controls": controls}
    heard = _heard_kit(km)
    for said in answer["keys"] if controls["trusted"] is not False else []:
        key = km.keys[DR.DRUM_FIRST_NOTE + said["second"] - 1]
        key.extra["heard"] = {"label": said["label"], "words": said["words"]}
        if heard["believe_it"] == ONE_OPINION and not key.human and said["label"] not in ("unsure", "silent"):
            key.audio_label = key.audio_label or key.label
            key.label, key.source, key.confidence = said["label"], "model", None
    km.set_roles(km.bound_roles())
    KT.save_kit_map(HOME, km.slot or 1, km)
    return heard


def _heard(heard: dict[str, Any]) -> dict[str, Any]:
    """What a model said about a sound, with how far to believe it."""
    controls, answer = heard["controls"], heard["answer"]
    doubts = ([] if heard["question"] == HE.SOUND.name else ["it was asked another question than today"]) + ([] if controls["trusted"] else [f"it got {controls['right']} of {controls['scored']} control questions about this sound right"]) \
        + ([] if heard["model"] in HE.proven(HOME, HE.SOUND) else [_UNPROVEN]) + (["it did not say what the sound is"] if answer["family"] == "unsure" and not answer["resembles"].strip() else [])
    return {"model": heard["model"], "at": heard["at"], **answer, "believe_it": ONE_OPINION if not doubts else "no: " + ", and ".join(doubts)}


def _heard_kit(km: KT.KitMap) -> dict[str, Any]:
    """What a model said about a kit as a whole, with how far to believe the names it gave the keys; {} when none was asked."""
    heard = km.extra.get("heard")
    if not heard:
        return {}
    trusted = heard["controls"]["trusted"]
    doubt = "it named too few drums to tell whether the names are on the right keys" if trusted is None else "its names do not lie over what was measured, so they may be a key off" if not trusted \
        else _UNPROVEN if heard["model"] not in HE.proven(HOME, HE.KIT) else None
    return {"model": heard["model"], "at": heard["at"], "kit": heard["kit"], "believe_it": f"no: {doubt}" if doubt else ONE_OPINION}


_UNPROVEN = "this model has not passed our test (scripts/eval_hearing.py)"


def _told(result: dict[str, Any]) -> dict[str, Any]:
    """What soundcheck says of a sound: its row in the table, with all that a model heard and how to write for it."""
    if "error" in result or "hint" in result:
        return {k: v for k, v in result.items() if k in ("error", "hint")}
    known, place = LB.load(HOME), result.get("place")
    card = LB.card_of(known, result["key"])
    row = _row(known, place) if place else {"sound": card["id"], "engine": card["engine"], **_about(known, card)}
    if card["kind"] == "synth":
        heard, more = _heard(card["heard"]) if card.get("heard") else None, {"how_to_write": SC.rules(card["check"])}
    else:
        km, new = _map_of(known, card), "tested" in result or "a_model_heard" in result
        heard, more = _heard_kit(km) or None, {"roles": _roles(km), "keys": km.describe() if new else f"sounds(\"{place or card['id']}\") names all 24"}
    heard = result.get("a_model_heard", heard)
    return {**{k: v for k, v in row.items() if k not in ("read", "a_model_heard", "keys")}, **more, **({"a_model_heard": heard} if heard else {}), "recording": f"check-{os.path.basename(_recording(known, card))[:-4]}"}


def _owe(place: str, held: str | None) -> str | None:
    """Note which sound a slot has to get back, for the case that the server is killed before it does that, and return it: what the slot
    held now, unless it was lent before and never got its own back. held=None: it has it."""
    with OWN_FILES:
        owed = dict(read_state().get("owed") or {})
        if held:
            owed.setdefault(place, held)
        else:
            owed.pop(place, None)
        update_state(owed=owed)
    return owed.get(place)


def _give_back(cfg: Config, place: str, held: str) -> None:
    """Put the sound that a slot held before it was borrowed back into it, or say how that is done."""
    try:
        _load_sounds(cfg, None, {place: LB.find(LB.load(HOME), held, _split(place)[0])}, aside=False)
    except (OSError, RuntimeError, ValueError) as e:
        raise RuntimeError(f"{place} still holds another sound than its own. load_sounds({{\"{place}\": \"{held}\"}}) puts that back ({e})") from e
    _owe(place, None)


def _in_a_borrowed_slot(cfg: Config, job: Job | None, cards: list[dict[str, Any]], told: dict[str, dict[str, Any]]) -> None:
    """Listen to sounds of one kind that are in no slot, one after the other in the last slot the bridge may use for that, which gets its own sound back."""
    place, held = next(p for p in reversed(list(LB.places(cards[0]["kind"]))) if cfg.allows_slot(p)), None
    try:
        for n, card in enumerate(cards, 1):
            done = _load_sounds(cfg, job, {place: card}, aside=n == 1, lent=n == 1)["loaded"][place]
            held = (read_state().get("owed") or {}).get(place)
            _stage(job, f"listening to {card['id']} in {place}, {n} of {len(cards)}")
            if "problem" in done:
                told[card["id"]]["error"] = done["problem"]
                continue
            with _device(cfg, job) as f:
                told[card["id"]].update(_listened(cfg, f, place, job))
    finally:
        if held:
            _give_back(cfg, place, held)


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True))
def soundcheck(slots: Annotated[list[str] | None, Param(description='like ["synth 3", "drum 2"], or ["synth"] for all eight; without it, all sixteen')] = None,
               sounds: Annotated[list[str] | None, Param(description="sounds of the library that are in no slot and that nobody has listened to: each is put into the last slot of its kind for its test, half a minute each, and that slot gets its own sound back. The sixteen slots are then left out unless slots names some")] = None,
               hear: Annotated[bool | None, Param(description="whether Google's Gemini listens too. Without it: to every sound no model has described yet, when the human has saved a key. false: nothing is sent to Google. true: also to those it has described before")] = None,
               again: Annotated[bool, Param(description="the whole test also for a sound that has had it")] = False,
               play: Annotated[bool, Param(description="false: only read the slots. Nothing is played, and new sounds come into the library without being listened to, which soundcheck(sounds=[...]) can do later")] = True,
               model: Annotated[str | None, Param(description=f"which Gemini, when not {GE.DEFAULT_MODEL}; get_status lists them under listeners")] = None, wait: bool | None = None) -> dict[str, Any]:
    """Find out what the slots hold now and what those sounds are like. Start every song with this. It reads the slots off the Field, about ten seconds for all sixteen, in which the Field is silent and shows its connect screen: which sound each holds, with every knob as it stands, also when the human has loaded another or turned something. Sounds the library does not have come into it. Then every sound that nobody has listened to is played: a synth sound for 20 s, a kit's 24 keys. The Mac measures what it can do, Gemini says what it resembles and is good for, and which drum each key is (one to two cents a sound, ten at most). In the reply, how_to_write says what the measurements mean for a part, and believe_it how far to go by the model's words; the human's come first. All of it stays with the sound. The recording can be heard and looked at under its id. Needs the tape to stand and no sequencer to run; the sound that was selected is selected again afterwards. get_guide("sounds") says how to choose from what comes back."""
    cfg, known = _cfg(), LB.load(HOME)
    places = _slots_to_check(cfg, slots) if slots or not sounds else []
    if not play:
        if sounds or hear or again:
            raise ValueError("play=false only reads the slots, so leave sounds, hear and again out")

        def read(job):
            had = {c["key"] for c in LB.in_library(known)}
            now = _read_slots(cfg, job, places)
            return {"slots": {p: _row(now, p) for p in places}, "new_in_library": [c["id"] for c in LB.in_library(now) if c["key"] not in had]}
        return _run_or_job("soundcheck", "soundcheck", 5.0 + 0.5 * len(places), wait, read)
    others = [LB.find(known, name) for name in sounds or []]
    if others:
        cfg.check("sound_design")
        for kind in {c["kind"] for c in others}:
            if not any(cfg.allows_slot(p) for p in LB.places(kind)):
                raise PermissionError(f"guided mode: no {kind} slot is in allowed_slots, so none can be borrowed for {', '.join(c['id'] for c in others if c['kind'] == kind)}")
    if hear:
        GE.api_key(HOME)                    # says what is missing before a note is played
    listening = hear is not False and GE.status(HOME)["configured"]

    def work(job):
        told: dict[str, dict[str, Any]] = {c["id"]: {"key": c["key"]} for c in others}              # by slot, or by the name of a sound
        with _sound_put_back(cfg, job):
            if places:
                _stage(job, "reading the slots")
                known = _read_slots(cfg, job, places)
                new: dict[str, str] = {}
                for place in places:
                    card, there = LB.card_in(known, place)
                    told[place] = {"key": card["key"], "place": place} if card else {"hint": there.get("error") or "the slot is empty"}
                    if card and (again or not _learnt(known, card)):
                        new.setdefault(card["key"], place)              # a sound that is in two slots is played once
                if new:
                    with _device(cfg, job) as f:
                        for n, place in enumerate(new.values(), 1):
                            _stage(job, f"listening to {place}, {n} of {len(new)}")
                            told[place].update(_listened(cfg, f, place, job))
            known = LB.load(HOME)
            for kind in LB.KINDS:
                todo = [c for c in others if c["kind"] == kind and (again or not _learnt(known, c))]
                if todo:
                    _in_a_borrowed_slot(cfg, job, todo, told)
        known = LB.load(HOME)
        for t in [t for t in told.values() if "key" in t and not {"error", "hint"} & t.keys()]:
            card = LB.card_of(known, t["key"])
            if card and _learnt(known, card):
                t["key"] = card["key"]
            else:                           # its twin in another slot, or the test itself, may have come to nothing
                t["error"] = "its test came to nothing"
        kept = {name: t["key"] for name, t in told.items() if "key" in t and not {"error", "hint"} & t.keys()}
        missing = [name for name, key in kept.items() if _undescribed(known, known["cards"][key])]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            asked = {key: pool.submit(_hear, cfg, job, key, model) for key in dict.fromkeys(kept[name] for name in (kept if hear else missing))} if listening else {}
            for key, answer in asked.items():
                try:
                    heard = _outcome(answer, job)
                except (ValueError, OSError, RuntimeError) as e:
                    heard = {"error": str(e)}
                for t in told.values():
                    if t.get("key") == key:
                        t["a_model_heard"] = heard
        return {"checked": {name: _told(told[name]) for name in (*places, *(c["id"] for c in others))},
                **({"no_model": f"nobody has said yet what {', '.join(missing)} sound like. Gemini would, once the human has saved a Google key (scripts/set-secret.sh)"} if missing and hear is None and not listening else {})}

    def seconds(card: dict[str, Any] | None, kind: str) -> float:          # as far as is known before the slots are read
        return 0.0 if card and _learnt(known, card) and not again else 28.0 if kind == "drum" else 23.0
    now = [(card := LB.card_in(known, p)[0], _split(p)[0], seconds(card, _split(p)[0])) for p in places] + [(c, c["kind"], seconds(c, c["kind"])) for c in others]
    asking = sum(bool(hear or takes or _undescribed(known, card)) for card, _, takes in now) if listening else 0
    return _run_or_job("soundcheck", "soundcheck", (5.0 + 0.5 * len(places) if places else 0.0) + sum(takes for *_, takes in now) + 10.0 * sum(bool(seconds(c, c["kind"])) for c in others) + 15.0 * -(-asking // 4), wait, work)


# ------------------------------------------------------------------ presets (engine, fx and lfo choice)

def _made(cfg: Config, preset: P.PresetFile, name: str, place: str | None, told: dict[str, Any]) -> dict[str, Any]:
    """Put a preset the bridge has made into the library, and into a slot when one is named."""
    with OWN_FILES:
        known = LB.load(HOME)
        had = (known["cards"].get(LB.content_key(preset)) or {}).get("id")
        card = LB.add(HOME, known, P.preset_bytes(preset), name, LB.MADE_HERE)
        LB.save(HOME, known)
    out = {"sound": card["id"], **({"note": f"with these settings it is just {had}, which the library has already"} if had else {}), "preset": preset.summary(), **told}
    if place is None:
        return {**out, "next": f"load_sounds({{\"synth N\": \"{card['id']}\"}}) puts it into a slot of your choice; soundcheck(sounds=[\"{card['id']}\"]) listens to it without that"}
    return {**out, **_load_sounds(cfg, None, {place: card}), "next": f"soundcheck([\"{place}\"]) listens to it; set_parameters shapes it and keep_sound saves the result"}


def _for_design(cfg: Config, slot: str | None) -> str | None:
    """The synth slot a new sound is to go into, if one is named, once it is clear that the bridge may."""
    cfg.check("sound_design")
    if slot is None:
        return None
    place = _place(slot)
    if not place.startswith("synth"):
        raise ValueError("this makes synth sounds: name a synth slot")
    cfg.check_slot(*_split(place), "sound_design")
    return place


IntoSlot = Annotated[str | None, Param(description='like "synth 3", to load it at once, which takes about ten seconds; without it, it only goes into the library')]


@mcp.tool(annotations=RW)
def author_synth_preset(name: str, engine: str | None = None, slot: IntoSlot = None, fx: str | None = None, lfo: str | None = None, fx_active: bool | None = None, lfo_active: bool | None = None,
                        knobs: list[float | None] | None = None, adsr: list[float | None] | None = None,
                        based_on: Annotated[str | None, Param(description="the sound of the library to start from, whatever its engine is")] = None,
                        voice: P.Voice | None = None, fx_knobs: list[float | None] | None = None, lfo_knobs: list[float | None] | None = None) -> dict[str, Any]:
    """Design a synth sound: the way to an engine, an effect or an LFO that no loaded sound has, because no MIDI message changes those. Name an engine (list_engines has them), and it starts from a factory preset of that, or name a sound in based_on. knobs (engine encoders 1-4), adsr (attack, decay, sustain, release), fx_knobs and lfo_knobs are fractions 0..1 of the way each encoder goes, null to leave one as it is. The last two go in the order of the type's four knobs (get_guide("effects")). A new effect or LFO starts the way a factory preset has it set up. voice sets what no MIDI message reaches: play_mode (poly, mono, legato or unison: values read off the Field's presets, none heard yet) and, as fractions, portamento, bend_range and volume. An effect or LFO is on when you name its type and otherwise as the sound had it; fx_active and lfo_active say otherwise, which with based_on alone switches one on or off without hands. For your own audio use author_sampler_preset. Names are written as the Field writes them (lowercase, digits, space, '-', '#', 12 characters; name_truncated says when they were changed). It goes into the library, and with slot onto the Field. Where a loaded sound already has the engine and the effect, turning its knobs with set_parameters and saving the result with keep_sound is quicker."""
    cfg = _cfg()
    place = _for_design(cfg, slot)
    known = LB.load(HOME)
    if based_on:
        card = LB.find(known, based_on, "synth")
        start = P.read_preset(LB.file_of(HOME, card))
        if engine and engine != start.engine:
            raise ValueError(f"{card['id']} is a {start.engine} sound, and a sound keeps its engine: name either")
    elif engine:
        start, card = LB.to_start_from(HOME, known, engine)
    else:
        raise ValueError("name an engine, or in based_on a sound to start from")
    pre, notes = AU.compose_synth_preset(start, name, fx, lfo, fx_active, lfo_active, knobs, adsr, voice, fx_knobs, lfo_knobs)
    return _made(cfg, pre, pre.name, place, {"made_from": card["id"], **notes})


@mcp.tool(annotations=RW)
def author_sampler_preset(wav_path: str, name: str, slot: IntoSlot = None, root_note: str | int = "C4", start_s: float | None = None, loop_in_s: float | None = None,
                          loop_out_s: float | None = None, end_s: float | None = None, loop: bool = True, direction: Literal["forward", "reverse"] = "forward",
                          gain: float | None = None, fine_tune: float = 0.0, fx: str | None = None, lfo: str | None = None,
                          loop_fade: float | None = None, fx_active: bool | None = None, lfo_active: bool | None = None,
                          adsr: list[float | None] | None = None, truncate: bool = False, voice: P.Voice | None = None,
                          fx_knobs: list[float | None] | None = None, lfo_knobs: list[float | None] | None = None) -> dict[str, Any]:
    """Make a synth sound of a WAV on this computer (a sample_from_take cut, a backup stem, any audio file): the Field's chromatic stereo sampler, 6 s at most. root_note (name like C4 or MIDI number) is the key that plays the sample as it was recorded. start_s, loop_in_s, loop_out_s and end_s are places in the sample, by default all of it, looping while a key is held; loop=false plays it once. gain 1.0 is its own level, fine_tune goes from -1 to 1, loop_fade from 0 to 1. fx, lfo, adsr, voice, fx_knobs and lfo_knobs work as in author_synth_preset; without them the sound has no effect and no LFO. The reply names under derived.unverified what has not been heard on a Field yet (reverse, loop=false, gain above 1). It goes into the library, and with slot onto the Field. get_guide("sampler") has the resampling loop and the limits. The path must lie under OP_BRIDGE_HOME when the server is confined for remote use (get_status says)."""
    cfg = _cfg()
    place = _for_design(cfg, slot)
    wav_path = _confine(wav_path)
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"no audio file at {wav_path}")
    pre, notes = SM.make_sampler_preset(wav_path, name, root_note, start_s, loop_in_s, loop_out_s, end_s, loop=loop, direction=direction,
                                        gain=gain, fine_tune=fine_tune, loop_fade=loop_fade, fx=fx, lfo=lfo,
                                        fx_active=fx_active, lfo_active=lfo_active, adsr=adsr, truncate=truncate, voice=voice, fx_knobs=fx_knobs, lfo_knobs=lfo_knobs)
    return _made(cfg, pre, pre.name, place, {"region": SM.sampler_region(pre), "derived": notes})


def _safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]+", "-", name).strip("-") or "sample"


@mcp.tool(annotations=RW)
def sample_from_take(take_id: str, start_s: float, end_s: float | None = None, name: str | None = None, fade_ms: float = 5.0, normalize_db: float | None = None) -> dict[str, Any]:
    """Cut a region out of a recorded take, audition or seed of the current session (its id, e.g. take-20260926-121031 or aud-20260926-121031; a WAV path also works, under OP_BRIDGE_HOME only when the server is confined) into sessions/<session>/samples/<name>.wav (get_status lists them): [start_s, end_s) in seconds of the take (end_s omitted = to the end), faded over fade_ms at both ends so it starts and ends at zero and loops without a click, optionally peak-normalized to normalize_db dBFS. Pass normalize_db=-1.0 unless you want the take's own level: the Field plays a sample at its recorded level, and a cut left at -22 dBFS came out about 16 dB quiet on the device. The cut keeps the take's sample rate and channels. Feed the path to author_sampler_preset (6 s at most; fits_sampler says whether it fits). This is the resampling loop: play a sound, record it, cut it, make a sound of it."""
    cfg = _cfg(); d = _sess_dir(cfg)
    src = _take_wav(cfg, take_id)
    out_dir = os.path.join(d, "samples")
    os.makedirs(out_dir, exist_ok=True)
    base = _safe_name(name or f"{os.path.splitext(os.path.basename(src))[0]}-{start_s:.2f}s")
    out = os.path.join(out_dir, base + ".wav")
    n = 1
    while os.path.exists(out):
        n += 1
        out = os.path.join(out_dir, f"{base}-{n}.wav")
    res = SM.trim_take(src, out, start_s, end_s, fade_ms=fade_ms, normalize_db=normalize_db)
    nxt = ("author_sampler_preset(wav_path=sample, name, slot, root_note)"
           if res["fits_sampler"] else
           f"{res['seconds']:.2f} s is longer than the synth sampler's 6 s: cut a shorter region for author_sampler_preset")
    if res["peak_dbfs"] < SM.SAMPLER_QUIET_DBFS:
        nxt = (f"the cut peaks at {res['peak_dbfs']} dBFS and the Field will play it that quiet: cut again with normalize_db=-1.0, "
               f"or pass gain above 1.0 when authoring. Then " + nxt)
    res.update({"source": src, "sample": out, "next": nxt})
    return res


def _kit_map(slot: int, known: dict[str, Any] | None = None) -> tuple[KT.KitMap | None, str, str | None]:
    """The map of the kit in a drum slot, what it is in words, and what to doubt about it."""
    known = known or LB.load(HOME)
    card = LB.card_in(known, f"drum {slot}")[0]
    if card is None:
        km = KT.load_kit_map(HOME, slot)
        return km, f"the map last made of drum slot {slot}", km and f"nobody has read which kit drum slot {slot} holds now, and this map may be of another: soundcheck([\"drum {slot}\"]) finds out"
    return _map_of(known, card), f"the map of {LB.called(card)}, the kit in drum slot {slot}", None


def _map_of(known: dict[str, Any], card: dict[str, Any]) -> KT.KitMap | None:
    """The newest saved map of a kit, or of the one it is a variant of when its keys still play the same."""
    saved, root = KT.saved_maps(HOME), LB.origin_of(known, card)
    keys = [card["key"], *card.get("was", []), *([root["key"], *root.get("was", [])] if LB.same_keys(card) else [])]
    return next((m for key in keys for m in saved if m.sound == key), None)


@mcp.tool(annotations=RO)
def validate_score(score: Annotated[dict[str, Any], Param(description='a score document, the format play takes and get_guide("score") describes')],
                   kind: Annotated[Kind | None, Param(description="the sound it is for, together with slot; without them the loaded one")] = None, slot: Slot | None = None) -> dict[str, Any]:
    """Check a score's format, the Field's limits and the session constraints without playing it. What does not fit the format comes back first; once it does, every other problem comes in one list. fit says what will not work on the sound it is for, by its soundcheck: chords on a sound that plays one note, notes too short for it to speak, or outside its range."""
    try:
        s = _score(score)
    except ValidationError as e:
        return {"ok": False, "problems": problems_in(e)}
    on = _for_sound(_cfg(), s, kind, slot)
    return {"ok": not on["problems"], "problems": on["problems"], "for": f"{kind} {slot}" if kind else _loaded(), "seconds": round(s.seconds(), 2), "max_polyphony": max_polyphony(s),
            "events": len(compile_events(s)) if not on["problems"] else None, "fit": on["fit"]}


@mcp.tool(annotations=RW)
def play(score: Score, record: bool = True, name: str | None = None, kind: OnKind = None, slot: Slot | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Play a score on a sound (kind and slot, loaded first), or on the loaded one; the reply says which it was. With record=true the Field's USB audio is captured and analysed (notes heard, timing, level, spectral movement) and saved as a take. A score longer than about 25 s runs as a background job (the reply carries a job_id to poll with job_status; wait=false forces a job, wait=true forces waiting)."""
    cfg = _cfg(); s = _score(score)
    on = _for_sound(cfg, s, kind, slot)
    if on["problems"]:
        return {"played": False, "problems": on["problems"]}
    return _run_or_job("play", name or "take", _expected(s), wait,
                       lambda job: {"played": True, **({"fit": on["fit"]} if on["fit"] else {}), **_perform(cfg, job, s, name or "take", record=record, **on["play"])[0]})


def _for_sound(cfg: Config, s: Score, kind: str | None, slot: int | None) -> dict[str, Any]:
    """A score made ready for the sound it is to be played on: the one that is named, which is loaded first, or whatever the
    bridge last put the Field on. What is wrong with it, how to load the sound, and what will not come out on it."""
    if (kind is None) != (slot is None):
        raise ValueError("kind and slot go together: give both to load a sound first, or neither for the loaded one")
    load, problems = _loading(cfg, kind, slot) if kind else (False, [])
    problems = problems + validate(s, cfg, percussion=_percussion(kind, loads=load))
    keyless = sorted({n.midi for n in s.notes if not DR.DRUM_FIRST_NOTE <= n.midi <= DR.DRUM_LAST_NOTE}) if _on_kit(kind) else []
    if keyless:
        problems.append(f"{f'{kind} {slot}' if kind else _loaded() or 'what is loaded'} is a drum kit, and its keys are MIDI {DR.DRUM_FIRST_NOTE} to {DR.DRUM_LAST_NOTE}, which {', '.join(map(midi_to_name, keyless[:6]))} "
                        f"{'are' if len(keyless) > 1 else 'is'} not: name the synth sound this is for with kind and slot")
    return {"problems": problems, "play": {"sound": (kind, slot) if kind else None, "load": load}, "fit": _fit(s, (kind, slot) if kind else None)}


def _loaded() -> str | None:
    """The sound the bridge last put the Field on, with its name when that is known; None when it has put it on none."""
    state = read_state()
    slot = state.get(f"{state.get('mode')}_slot")
    if not slot:
        return None
    card, _ = LB.card_in(LB.load(HOME), place := f"{state['mode']} {slot}")
    return place + (f", {LB.called(card)}" if card else "")


def _perform(cfg: Config, job: Job | None, score: Score, name: str, *, kind: str = "take", record: bool = True, reel: Reel | None = None, track: int | None = None,
             bar: int = 1, layer: bool = False, begins: float | None = None, sound: tuple[str, int | None] | None = None, load: bool = True, extra: dict[str, Any] | None = None,
             from_first: bool = False, **playing) -> tuple[dict[str, Any], TakeResult]:
    """Play a validated score and keep the take, the way every playing tool does. `sound` is what the score is for (kind and
    slot, or only the mode), loaded first unless `load` is false. `reel` is given for a part that goes to tape. The bridge then
    looks where it is to go, winds the tape to `bar`, starts the recording, times the notes by the tape, and looks afterwards
    whether the part is on it; `begins` says when that first sounds, in seconds from beat 0, where it is not with its first note.
    Where the human has to arm the tape instead, the part goes out without a tempo change, which would cancel the arm, and does
    not load a sound the bridge has already loaded, in case that does too. The tape is stopped at the end whatever happens. What
    the Field played by itself meanwhile is kept in beats, from the score's beat 0 or, with `from_first`, from its own first
    note. Returns what the tool reports, and the player's result."""
    rolls, armed = reel is not None and not reel.by_hand, reel is not None and bool(reel.by_hand)
    state = read_state()
    there = bool(armed and sound and load and state.get("mode") == sound[0] and sound[1] in (None, state.get(f"{sound[0]}_slot")))
    load = load and not there
    taped: dict[str, Any] = {}
    with _device(cfg, job) as f:
        if sound and load:
            _load(f, *sound)
        with _on_tape(f, reel, bar) if reel else contextlib.nullcontext():
            if rolls:
                track = _right_track(f, track, job)
                score, taped = _at_the_tapes_tempo(cfg, f, score)
                if begins is None:
                    begins = min((n.start for n in score.notes), default=0.0) * score.spb
                place = T.Place(bar, score.spb, begins, score.seconds())
                over = _free_place(f, place, track, layer, job)
            _stage(job, "recording to tape" if reel else "playing")
            try:
                res = play_score(f, score, record=record or rolls, latency_ms=cfg.latency_ms, set_tempo=reel is None, percussion=_on_kit(sound and sound[0]),
                                 cancel=_cancel(job), track=track, roll=rolls, **playing)
            finally:
                if armed:
                    f.cc("tape_stop", 127)
        if rolls:
            taped = {**({} if track else {"track_not_seen": _TRACK_NOT_SEEN}), "bar": bar, **taped, "on_tape": _found_on_tape(f, job, res.recording, res.t_score_start_sample, place, over)}
    _stage(job, "saving")
    on = _loaded() or "whatever was loaded: the bridge has put the Field on no sound yet"
    out: dict[str, Any] = {"sound": on, "seconds": round(res.seconds, 2), "events": res.events, **({"tape_track": track, **taped} if rolls else {})}
    if armed:
        out["armed_by_hand"] = f"{reel.by_hand}. So the take is where the human left the tape" + (f", not at bar {bar}" if bar > 1 else "")
    if sound and load and armed:
        out["loaded_after_arming"] = ("the sound was loaded after the human armed the track, and whether the Field stays armed through that is untested: "
                                      "check that the tape recorded, and next time call select_sound before they arm")
    if there:
        out["not_loaded"] = (f"the Field was last set to {sound[0]} {sound[1] or 'mode'}, so nothing was loaded after the human armed the track; "
                             "had they changed the sound by hand since, that one is on the take")
    if record:
        caught = {"caught": SQ.in_beats(res.caught, res.field_bpm or score.tempo, from_first)} if res.caught else {}
        out.update(_keep_take(cfg, res.recording, new_id(name), {"score": score.model_dump(), "sound": on, **(extra or {}), "analysis": res.analysis, **caught,
                                                                 "kind": "tape" if reel else kind, "tape_track": track, **taped}))
        if caught:
            out["caught"] = {"notes": len(res.caught), "tempo": caught["caught"]["tempo"], "next": f'score_from_take("{out["take_id"]}") gives the notes the Field played by itself as a score'}
    return out, res


def _at_the_tapes_tempo(cfg: Config, f: Field, score: Score) -> tuple[Score, dict[str, Any]]:
    """A score made ready for a tape that keeps the time itself: the Field is set to the score's tempo when it has another, and
    a tempo MIDI cannot reach gives way to the next one, because the bars of the tape are the Field's. No clock goes out."""
    own, said = read_state().get("tempo_bpm"), {}
    if not own or abs(own - score.tempo) >= SAME_TEMPO:
        cfg.check("tempo_change")
        step = tempo_cc_value(score.tempo)
        f.cc("tempo", step)
        time.sleep(0.05)
        was, own = own, cc_value_to_tempo(step)
        said["tempo_changed"] = f"the Field was at {was or 0:g} BPM and is at {own:g} now. Parts recorded at another tempo do not fit bars of this one"
    return score.model_copy(update={"tempo": own, "send_clock": False}), said


def _keep_take(cfg: Config, rec: Recording | None, tid: str, record: dict[str, Any], folder: str = "takes") -> dict[str, Any]:
    """Keep what was recorded the way every recording tool does: the live pair as <id>.wav, in 10-channel mode the main mix
    beside it as <id>-mix.wav, the live pair's spectrogram with the marks, and `record` as JSON. Returns what a tool reports
    for it."""
    stem = os.path.join(_sess_dir(cfg), folder, tid)
    files: dict[str, Any] = {"wav": None if rec is None else rec.save(stem + ".wav")}
    shown: dict[str, Any] = {}
    if rec is not None and rec.live_pair and not (record.get("analysis") or {}).get("silent"):
        an.spectrogram_png(rec.mono, rec.samplerate, stem + ".png", marks=rec.marks)
        shown["spectrogram"] = f'view_spectrogram("{tid}")'
        if rec.audio.shape[1] >= 10 and rec.live_pair != MAIN_MIX:
            files["mix_wav"] = rec.save(stem + "-mix.wav", MAIN_MIX)
            shown["main_mix_id"] = tid + "-mix"
            if len(sounding_tracks(rec.audio)) > 1:             # it was played over other tracks: how do they stand to each other?
                record["mix"] = an.mix_table(rec.audio, rec.samplerate, usb_layout(rec.audio.shape[1]), (record.get("score") or {}).get("tempo"))
                shown["mix"] = HE.mix_facts(record["mix"])
    write_json(stem + ".json", {"id": tid, **record, **files})
    return {"take_id": tid, **files, "analysis": record.get("analysis"), **shown}


@mcp.tool(annotations=RW)
def run_sequencer(chords: Annotated[list[list[str | int]] | None, Param(description="leave out to play nothing and only listen to one that runs by itself")] = None,
                  beats: Annotated[float, Param(gt=0, description="how long each chord is held, or how long to listen")] = 4.0,
                  tempo: Annotated[float | None, Param(ge=40, le=180, description="BPM to set; without it the Field keeps the tempo it has. One that does not send its clock is set to the last tempo known when chords are played")] = None,
                  velocity: Velocity = 100, gap_beats: Annotated[float, Param(ge=0, description="let go this long before the next chord")] = 0.0,
                  tail_seconds: Annotated[float, Param(ge=0, le=20)] = 1.5, name: str | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Play chords (or single keys, [["C4"]]) into the sequencer the human has switched on, and catch every note it makes of them: the Field sends its sequencers' notes back with their strength and length. The way to an arpeggio, a tombola's bounces, or whatever the human has stored in endless, pattern or finger, as notes to edit: the reply holds the audio take and, up to 64 notes, the score; score_from_take cuts, straightens or transposes it. Without chords it only listens, to one that runs by itself because its HOLD is lit, which is how PATTERN has to run; beat 0 is then the first note. Switch the sequencer off before playing the score. Choosing a sequencer, switching it on and turning its encoders is the human's (human_steps enable_sequencer, arpeggio_setup ...): no MIDI message does it, and notes sent over MIDI are played by a sequencer, never stored in it. Of sketch only the sound can be had: it sends one and the same note for everything. On a drum kit a chord names keys like a pattern row does. record_to_tape and play catch a sequencer's notes in the same way."""
    cfg, state = _cfg(), read_state()
    known = [_keys(state.get("mode"), state.get("drum_slot"), chord) for chord in chords or []]

    def written(own: float | None) -> tuple[Score, list[str], list[str]]:
        """The score, at the tempo the Field keeps by itself or at one to set; why it sends no clock; what is wrong with it."""
        bpm = min(300.0, max(20.0, own)) if own else cc_value_to_tempo(tempo_cc_value(tempo or state.get("tempo_bpm") or 100.0))
        score, no_clock = (SQ.held_chords_score(known, beats, bpm, velocity=velocity, gap_beats=gap_beats, tail_seconds=tail_seconds) if known
                           else Score(tempo=bpm, length_beats=beats, tail_seconds=0.0)), []
        if tempo or known and not own:
            score, no_clock = _fit_clock(score, cfg)
        else:                               # the Field keeps the time: neither a tempo nor a clock may go out
            score = score.model_copy(update={"send_clock": False})
        return score, no_clock, validate(score, cfg, percussion=_percussion())

    score, no_clock, problems = written(None)
    if not tempo and not problems:          # nothing is asked of the Field for a call that is refused anyway
        own = _ask_the_field(cfg, find_midi_output(), find_audio_input()).get("tempo_bpm")
        if own:
            score, no_clock, problems = written(own)
    if problems:
        return {"played": False, "problems": problems}

    def work(job):
        kept, res = _perform(cfg, job, score, name or "sequencer", kind="sequencer", from_first=not known)
        out: dict[str, Any] = {"played": True, **kept, **({"warnings": no_clock} if no_clock else {})}
        if not res.caught:
            out["hint"] = ("the Field sent no notes back, so no sequencer was " + ("on: " if known else "running by itself: turn its orange encoder until HOLD lights up. ") + human_steps("enable_sequencer")
                           + " If one was on, its notes do not leave the Field: shift + COM, T1, midi, set notes to both.")
        elif len(res.caught) <= 64:
            out["score"] = _caught_score(cfg, kept["take_id"])["score"]
        return out
    return _run_or_job("run_sequencer", name or "sequencer", _expected(score), wait, work)


def _caught_score(cfg: Config, id: str, **cut) -> dict[str, Any]:
    """The notes a take or a seed holds beside its audio, as a score: score_from_take without the MCP part."""
    record = _take_json(cfg, id)
    if not record:
        raise FileNotFoundError(f"no take or seed {id!r} in session {cfg.current_session}; list_takes and list_seeds show the ids")
    if "caught" in record:
        by, tempo, notes = "a sequencer, or somebody at the keys", record["caught"]["tempo"], record["caught"]["notes"]
    elif record.get("captured"):
        by, tempo = "the player", record.get("field_tempo_bpm") or (record.get("tempo_guess") or {}).get("bpm") or 120.0
        notes = [[n["t"] * tempo / 60.0, (n["duration"] or 0.5) * tempo / 60.0, n["pitch"], n["velocity"]] for n in record["notes"]]
    else:
        raise ValueError("in this take the Field played only what it was sent, which is the score get_take shows: no sequencer was on")
    if not notes:
        raise ValueError(f"no key was pressed in {id!r}: it holds only what else the player did, a knob or the pitch wheel")
    kit = "hits_checked" in (record.get("analysis") or {})
    score = SQ.caught_score(notes, tempo, **cut)
    if not score["notes"]:
        raise ValueError(f"no note begins there; the {len(notes)} notes run from beat {notes[0][0]:g} to {max(n[0] + n[1] for n in notes):g}")
    if not kit:
        score["notes"] = [{**n, "pitch": midi_to_name(n["pitch"])} for n in score["notes"]]
    return {"score": score, "notes": len(score["notes"]), "played_by": by, "all_notes": len(notes), "last_beat": round(max(n[0] + n[1] for n in notes), 2)}


@mcp.tool(annotations=RO)
def score_from_take(id: str, start_beat: Annotated[float, Param(ge=0)] = 0.0, beats: Annotated[float | None, Param(gt=0, description="length of the cut; without it, to the end")] = None,
                    grid: Annotated[float | None, Param(gt=0, le=4, description="put every start on this grid, in beats: 0.25 is a 16th, 0.3333 an 8th triplet")] = None,
                    transpose: Annotated[int, Param(ge=-48, le=48, description="semitones")] = 0) -> dict[str, Any]:
    """Turn what was played into a score: the notes a sequencer made during a take (run_sequencer, play, record_to_tape), or the keys the human played in a seed. Beats run from the take's beat 0, or a seed's first note, at the tempo of the Field's own clock. Cut the bars worth keeping with start_beat and beats, which then start at beat 0 and end with the cut; grid straightens loose playing or a tombola, and of two equal notes on one step the stronger stays. The score goes into play, record_to_tape or a clip of an arrangement as it is, on any sound. On a drum kit the pitches are MIDI numbers."""
    return _caught_score(_cfg(), id, start_beat=start_beat, beats=beats, grid=grid, transpose=transpose)


@mcp.tool(annotations=OVERWRITES)
def record_to_tape(score: Score, name: str | None = None, kind: OnKind = None, slot: Slot | None = None, track: ForTrack = None, bar: TapeBar = 1, layer: Layer = False, wait: bool | None = None,
                   ready: Annotated[AcceptedElicitation[TapeReady] | Asked, Resolve(_tape_for_score)] = None) -> dict[str, Any]:
    """Record a part on the Field's tape. All the human does is select the track (get_status shows which one is): the bridge sets the Field to the score's tempo, winds the tape to `bar`, listens whether the track is free where the part begins, starts the recording, plays the score in time with the tape, so that parts recorded one after another line up within a millisecond, stops, and plays the first seconds back: on_tape says whether the part is there (found: null when the tape does not tell). A take is added to one that is already there and does not replace it. So nothing is recorded then, unless layer=true asks for it: have the human take the old one off first (human_steps tape_undo or tape_edit). With USB audio in stereo neither the track nor an earlier take on it can be seen: the part is recorded all the same, and track_not_seen says so. Name the sound it is for with kind and slot, or it is recorded on the loaded one; the reply says which it was. This takes firmware 1.7.6 and the Field's clock; without them armed_by_hand says why, and the human has to select the track and arm the recording before each call (a client that shows forms asks for it, otherwise relay human_steps arm_recording): the first note then starts it where the tape stands, and no tempo change is sent, which would cancel the arm. Parts longer than about 25 s run as a background job."""
    cfg = _cfg(); s = _score(score)
    on = _for_sound(cfg, s, kind, slot)
    if on["problems"]:
        return {"recorded": False, "problems": on["problems"]}
    reel, track, stop = _before_tape(cfg, ready, s.seconds(), s.tempo, track, bar)
    if stop:
        return {"recorded": False, **stop}

    def work(job):
        return {"recorded": True, "tape_track": track, **({"fit": on["fit"]} if on["fit"] else {}), **_perform(cfg, job, s, name or "tape-take", reel=reel, track=track, bar=bar, layer=layer, **on["play"])[0]}
    return _run_or_job("record_to_tape", name or "tape-take", _expected(s, tape=True), wait, work)


@mcp.tool(annotations=RO)
def list_takes() -> list[dict[str, Any]]:
    """The takes of the current session, oldest first, with their kind (take, sequencer, tape, vocoder, input, audition), length in seconds, notes or drum hits heard, peak level and, when it is known, the tape track."""
    import soundfile as sf
    d = os.path.join(_sess_dir(_cfg()), "takes")
    out = []
    for tid in _recent_ids(d):
        j = read_json(os.path.join(d, tid + ".json")); a = j.get("analysis") or {}
        wav = j.get("wav"); secs = None
        if wav and os.path.exists(wav):
            try:
                info = sf.info(wav); secs = round(info.frames / info.samplerate, 2)
            except Exception:
                pass
        heard = a.get("notes_heard", a.get("hits_heard"))
        if isinstance(heard, dict):                 # an audition keeps how far each note stood out
            heard = sum(1 for v in heard.values() if v is not None and v >= an.HEARD_DB)
        out.append({"id": j.get("id", tid), "kind": j.get("kind"), "seconds": secs, "notes_heard": heard, "peak_db": a.get("peak_db"),
                    "tape_track": j.get("tape_track")})
    return out


@mcp.tool(annotations=RO)
def get_take(take_id: str) -> dict[str, Any]:
    """Full record of a take: score and analysis."""
    cfg = _cfg(); path = _find(cfg, take_id, ".json", ("takes",))
    if path is None:
        raise FileNotFoundError(f"no take {take_id!r} in session {cfg.current_session}; list_takes shows the ids")
    return read_json(path)


TAKE_FOLDERS = ("takes", "seeds", "samples", "backups")    # where a session keeps audio a tool can be pointed at by id


def _find(cfg: Config, id: str, ext: str, folders: tuple[str, ...] = ("takes", "seeds")) -> str | None:
    """The path of a file the current session keeps under an id, None when none of the folders holds one."""
    d, name = _sess_dir(cfg), _id(id) + ext
    return next((p for p in (os.path.join(d, sub, name) for sub in folders) if os.path.exists(p)), None)


def _take_wav(cfg: Config, id: str) -> str:
    """The WAV behind an id in the current session: a take, audition or seed (its record's own wav field wins), a cut in
    samples/ or a stem in backups/; a .wav suffix on the id is allowed. A path to a WAV also works, under OP_BRIDGE_HOME
    only when the server is confined, and so does the path a record names: a record is a file like any other, and one
    that points out of home must not be the way around the limit."""
    if id.lower().endswith(".wav") and (os.sep in id or os.path.isfile(os.path.expanduser(id))):
        p = _confine(id)
        if os.path.isfile(p):
            return p
        raise FileNotFoundError(f"no WAV at {id}")
    tid = id[:-4] if id.lower().endswith(".wav") else id
    if tid.startswith("check-") and os.path.isfile(LB.audio(HOME, _id(tid)[6:])):
        return LB.audio(HOME, tid[6:])
    for sub in TAKE_FOLDERS:
        record = _find(cfg, tid, ".json", (sub,))
        own = read_json(record).get("wav") if record else None
        wav = own if own and os.path.exists(own) else _find(cfg, tid, ".wav", (sub,))
        if wav:
            _confine(wav)
            return wav
    raise FileNotFoundError(f"no WAV for {id!r} in session {cfg.current_session}: not in its takes, seeds, samples or backups (list_takes and list_seeds show the ids)")


def _take_json(cfg: Config, id: str) -> dict[str, Any]:
    """The record of a take, audition or seed, {} when there is none."""
    path = _find(cfg, id, ".json")
    return read_json(path) if path else {}


def _take_png(cfg: Config, id: str) -> str:
    """The spectrogram drawn when a take, audition or seed was saved."""
    path = _find(cfg, id, ".png")
    if path is None:
        raise FileNotFoundError(f"no spectrogram for {id!r} in session {cfg.current_session}")
    return path


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True))
def listen_to_take(id: str, start_s: float = 0.0, seconds: Annotated[float | None, Param(description="1 to 30; without it 15, or for a mix as much as there is, up to 30")] = None,
                   question: str | None = None, channels: list[int] | None = None,
                   max_tokens: int | None = None, timeout_seconds: float = 300.0,
                   wait: bool | None = False, backend: Literal["local", "gemini"] = "local",
                   model: str | None = None, intent: Annotated[str | None, Param(description="for a mix: what it is meant to do, in a sentence, like \"the new bass should carry the chords without covering the kick\"")] = None) -> dict[str, Any]:
    """Describe a saved take, seed, audition, sample cut or backup stem (by id), or an absolute WAV path (under OP_BRIDGE_HOME only when the server is confined), with an audio model.
    Default backend='local' uses offline Qwen2-Audio. Explicit backend='gemini' uploads the
    excerpt and question to Google, using the saved GEMINI_API_KEY; API charges may apply.
    get_status lists the Gemini models under listeners. No automatic retries.
    With intent (gemini only) it judges a mix: the id is a take recorded over other tracks, or the -all file of a backup_tape.
    The model gets the main mix, what it is meant to do and what plays on each track, and says whether it works and what to
    change. measured tells how the tracks stand to each other, and is the surer of the two: believe_it says whether the model has
    passed our test on mixes.
    max_tokens defaults to 256 locally or 2048 for Gemini (4096 with intent; including thinking; maximum 4096).
    Select 1–30 seconds; channels are 1-based (default: first stereo pair, the Field main mix).
    Returns a background job by default; poll job_status and use cancel_job to stop inference.
    Cancelling closes the local connection; Google may still bill a request already received.
    Saves an excerpt and review with source timestamps, measured levels and fallible observations.
    Gemini reviews include usage, estimated cost and usable=false for blocked/truncated answers.
    Does not play, record, alter the source audio or access the Field. It cannot verify exact chords,
    notes, BPM or aesthetic quality. Compare stems/variants and combine observations with measurements.
    """
    from pathlib import Path
    if intent is not None:
        if backend != "gemini":
            raise ValueError("intent goes with backend='gemini': the local model cannot judge a mix")
        if question is not None:
            raise ValueError("ask either with intent, whether a mix does what it should, or a question of your own")
        if not 1 <= len(intent.strip()) <= 300:
            raise ValueError("say in a sentence, 300 characters at most, what the mix is meant to do")
    cfg = _cfg()
    by_path = os.path.isabs(os.path.expanduser(id))
    if by_path:
        source = str(Path(_confine(id)).resolve(strict=True))      # a WAV by path: under OP_BRIDGE_HOME only when confined
    else:
        source = _take_wav(cfg, id)
    report_dir = Path(_sess_dir(cfg)) / "reviews"
    asked, measured = None, {}
    if intent:
        source, seconds, table, over = _mix_to_judge({} if by_path else _take_json(cfg, id), id, source, start_s, seconds)
        asked, measured = HE.mix_question(intent, {} if by_path else _on_the_tracks(cfg, id)), {"measured": HE.mix_facts(table), "measured_over": over}
    seconds, question = seconds or 15.0, question or LI.DEFAULT_QUESTION
    LI.validate_options(start_s, seconds, question, max_tokens, timeout_seconds, backend, model)

    def work(job):
        review = LI.listen(HOME, source, report_dir, start_s=start_s, seconds=seconds,
                           question=question, channels=channels, max_tokens=max_tokens,
                           timeout_seconds=timeout_seconds, cancel=_cancel(job), progress=lambda text: _stage(job, text), backend=backend, model=model,
                           system=asked.system if asked else None, schema=asked.schema if asked else None)
        if asked:
            answer = review.get("answer")
            review["believe_it"] = ("no: there is no usable answer" if not answer else "no: it did not say what it hears" if not answer["heard"].strip() else ONE_OPINION if review["model_id"] in HE.proven(HOME, asked)
                                    else "no: this model has not passed our test on mixes. Go by measured, and ask the human whether they hear what it says")
        return {**review, **measured}
    return _run_or_job("listen_to_take", "listen", 60.0, wait, work)


def _mix_to_judge(record: dict[str, Any], id: str, source: str, start_s: float, seconds: float | None) -> tuple[str, float, dict[str, Any], str]:
    """The recording of the main mix behind an id, how many seconds of it to listen to, how the tracks stand to each other in it,
    and over which stretch that was measured: of a take only the mix is kept, and what was measured when it was made."""
    import soundfile as sf
    kept = bool(record.get("mix") and record.get("mix_wav"))
    source = record["mix_wav"] if kept else source
    info = sf.info(source)
    if not kept and info.channels < 10:
        raise ValueError(f"{id!r} holds no mix with its tracks: name a take that was recorded over other tracks, or the -all file of a backup_tape made with USB audio in 10-channel mode")
    left = info.duration - start_s
    if left < 1:
        raise ValueError(f"start_s {start_s:g} leaves less than a second of {id} ({info.duration:.1f} s)")
    seconds = min(seconds or 30.0, 30.0, left)
    if kept:
        return source, seconds, record["mix"], f"the whole take, {info.duration:.0f} s"
    audio, sr = sf.read(source, start=int(start_s * info.samplerate), frames=int(seconds * info.samplerate), dtype="float32", always_2d=True)
    return source, seconds, an.mix_table(audio, sr, usb_layout(info.channels), read_state().get("tempo_bpm")), f"{start_s:g} to {start_s + seconds:.0f} s"


def _on_the_tracks(cfg: Config, id: str) -> dict[str, str]:
    """What the bridge had recorded last on each tape track in this session when a take or a tape backup was made, by the name of
    the part or of the take. {} for a mix from elsewhere."""
    folder = os.path.join(_sess_dir(cfg), "takes")
    takes, id = _recent_ids(folder), id.removesuffix("-mix")
    if id in takes:
        takes = takes[: takes.index(id) + 1]
    else:
        backup = os.path.join(_sess_dir(cfg), "backups", id.removesuffix(".wav") + ".wav")
        takes = [t for t in takes if os.path.exists(backup) and os.path.getmtime(os.path.join(folder, t + ".json")) < os.path.getmtime(backup)]
    out = {}
    for tid in takes:
        record = read_json(os.path.join(folder, tid + ".json"))
        if record.get("kind") == "tape" and record.get("tape_track"):
            out[f"track{record['tape_track']}"] = record.get("part") or tid.rsplit("-", 2)[0]
    return out


@mcp.tool(annotations=RO)
def view_spectrogram(id: str, log_frequency: bool = False, max_hz: float = 8000.0) -> Image:
    """The spectrogram image of a take, audition or seed (time left to right, frequency bottom to top, red lines are score marks). log_frequency=true draws it from the audio on a logarithmic axis from 30 Hz, which shows bass and low-mid detail the linear view hides. Sample cuts, backup stems and main mixes, named by their file stem, have no saved picture and are always drawn."""
    cfg = _cfg()
    as_saved = not log_frequency and max_hz == 8000.0 and not id.lower().endswith(".wav")      # a WAV's path or name has none
    saved = _find(cfg, id, ".png") if as_saved else None
    if saved:
        return Image(path=saved)
    import io
    import soundfile as sf
    x, sr = sf.read(_take_wav(cfg, id), dtype="float32", always_2d=True)
    png = io.BytesIO()
    an.spectrogram_png(x.mean(axis=1), sr, png, max_hz=max_hz, log_frequency=log_frequency)
    return Image(data=png.getvalue(), format="png")


@mcp.tool(annotations=RO)
def hear_take(id: str, start_s: float = 0.0, seconds: Annotated[float, Param(gt=0, le=30)] = 10.0, channels: list[int] | None = None) -> Audio:
    """The sound of a take, audition, seed, sample cut or backup stem (by id) as an MCP audio block (16-bit WAV), for clients and models that take audio input. A text-only model sees only that audio arrived: for words about the sound use listen_to_take, for numbers measure_take, for a picture view_spectrogram. start_s and seconds (30 at most) cut the excerpt; channels are 1-based (default: the first two, the live pair of a saved take). The whole file is also the resource opbridge://takes/{id}.wav."""
    import io
    import soundfile as sf
    cfg = _cfg(); wav = _take_wav(cfg, id)
    info = sf.info(wav)
    first = int(max(0.0, start_s) * info.samplerate)
    if first >= info.frames:
        raise ValueError(f"start_s {start_s} is past the end of {id} ({info.frames / info.samplerate:.2f} s)")
    x, sr = sf.read(wav, start=first, frames=int(seconds * info.samplerate), dtype="float32", always_2d=True)
    picked = channels or list(range(1, min(2, x.shape[1]) + 1))
    bad = [c for c in picked if not 1 <= c <= x.shape[1]]
    if bad:
        raise ValueError(f"channels {bad} do not exist; the file has {x.shape[1]}")
    buf = io.BytesIO()
    sf.write(buf, np.clip(x[:, [c - 1 for c in picked]], -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return Audio(data=buf.getvalue(), format="wav")


@mcp.tool(annotations=RO)
def measure_take(id: str, f0_hz: float | None = None, start_s: float = 0.0, end_s: float | None = None) -> dict[str, Any]:
    """Deeper numbers for a take, audition, seed, sample cut or backup stem, by id (optionally a time window): level and peak, six band levels (sub, bass, low_mid, mid, presence, air, dBFS), a pitch track summary (median f0, note, cents, stability, voiced fraction), the levels of the first twelve harmonics against f0 (given, or the pitch track's), periodic movement (rate in Hz, prominence, swing in dB: a phaser, LFO or tremolo shows here), and onset count with the times of the first twelve in the file. view_spectrogram(id, log_frequency=true) shows the same audio as a picture."""
    import soundfile as sf
    cfg = _cfg()
    wav = _take_wav(cfg, id)
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    x = audio.mean(axis=1).astype(np.float64)
    a, b = int(max(0.0, start_s) * sr), len(x) if end_s is None else min(len(x), int(end_s * sr))
    if b - a < sr // 4:
        raise ValueError(f"{start_s:g} to {b / sr:.2f} s of {len(x) / sr:.2f} s holds less than a quarter second of audio")
    x = x[a:b]
    out: dict[str, Any] = {"id": id, "wav": wav, "seconds": round(len(x) / sr, 2), "window": [round(a / sr, 2), round(b / sr, 2)],
                           "rms_db": round(an.rms_db(x), 1), "peak_db": round(an.peak_db(x), 1), "bands_dbfs": an.band_levels(x, sr)}
    ts, f0, conf = an.pitch_track(x, sr)
    ps = an.pitch_summary(f0, conf)
    ps["vibrato"] = an.pitch_modulation(ts, f0)
    out["pitch"] = ps
    step = max(1, len(f0) // 24)
    out["pitch_track_hz"] = [round(float(v), 1) for v in f0[::step]]
    if audio.shape[1] >= 8:                 # all channels of the Field, as backup_tape keeps them
        out["mix"] = an.mix_table(audio[a:b], sr, usb_layout(audio.shape[1]), read_state().get("tempo_bpm"))
    ref = f0_hz or ps.get("f0_hz")
    if ref:
        H, hop = an.harmonic_levels(x, sr, float(ref), n_harm=12)
        mean = H.mean(axis=1)
        out["harmonics_db_rel_h1"] = [round(float(v - mean[0]), 1) for v in mean]
        out["modulation"] = an.modulation_rate(x, sr, float(ref)) if len(x) > 2 * sr else {"rate_hz": None, "prominence": 0.0, "swing_db": 0.0, "note": "under two seconds"}
    onsets = an.onset_times(x, sr)
    out["onsets"] = {"count": len(onsets), "first_s": [round(a / sr + t, 2) for t in onsets[:12]]}
    return out


@mcp.tool(annotations=RO)
def speech_intelligibility(id: str, speech_wav: str | None = None) -> dict[str, Any]:
    """STOI score (0-1) of a vocoder or vocal take against the speech that was sent (the take's own speech file by default, or any WAV, under OP_BRIDGE_HOME only when the server is confined): the measure that ranks vocoder settings reliably. About 0.75 is clearly intelligible on the Field's vocoder, below 0.5 is mush."""
    import soundfile as sf
    cfg = _cfg()
    ref = speech_wav or _take_json(cfg, id).get("speech_wav")
    if ref:
        _confine(ref)             # given or named by the take's record: under OP_BRIDGE_HOME only when confined
        ref = os.path.expanduser(ref)
    if not ref or not os.path.exists(ref):
        raise ValueError("no speech file for this take; pass speech_wav")
    rec, rsr = sf.read(_take_wav(cfg, id), dtype="float32", always_2d=True)
    spk, ssr = sf.read(ref, dtype="float32", always_2d=True)
    out = an.speech_intelligibility(spk, ssr, rec, rsr)
    out.update({"id": id, "speech_wav": ref})
    return out


# ------------------------------------------------------------------ tape, mixer, master

@mcp.tool(annotations=RW)
def tape(action: TapeAction) -> str:
    """Tape transport: play, stop, start (rewind to the beginning), end, prev_bar, next_bar, loop_in, loop_out, loop_toggle. record_to_tape records a part."""
    cfg = _cfg(); cfg.check("transport")
    with _device(cfg) as f:
        return T.transport(f, action)


@mcp.tool(annotations=SETS)
def set_tempo(bpm: Annotated[float, Param(ge=40, le=180, description="BPM, the Field's range")]) -> dict[str, Any]:
    """Set the Field's tempo (CC 80). MIDI reaches whole BPM from 52 to 166 and every second one from 40 to 50 and 168 to 180; bpm_set is what the Field got. Scores also carry their own tempo for the MIDI clock they send."""
    cfg = _cfg(); cfg.check("tempo_change"); cfg.check("transport")
    refused = tempo_problem(bpm, cfg)
    if refused:
        raise PermissionError(refused)
    v = tempo_cc_value(bpm)
    with _device(cfg) as f:
        f.cc("tempo", v)
    return {"bpm_requested": bpm, "bpm_set": cc_value_to_tempo(v), "cc80": v}


@mcp.tool(annotations=SETS)
def set_mixer(track: Track, volume: CCValue | None = None, pan: CCValue | None = None, mute: bool | None = None) -> dict[str, Any]:
    """Tape track 1-4 mixer: volume 0-127, pan 0-127 (64 centre), mute. The USB pairs come after the mixer, so a take and the stems of backup_tape carry these values, and a muted track is a silent stem. Nothing reads them back. In a score's cc they are mixer_volume, mixer_pan and mixer_mute with channel 1-4."""
    cfg = _cfg(); cfg.check("mixer")
    with _device(cfg) as f:
        return T.set_mixer(f, track, volume, pan, mute)


@mcp.tool(annotations=SETS)
def set_master(values: dict[str, CCValue]) -> dict[str, Any]:
    """Master bus, values 0-127: eq_low, eq_mid, eq_high; drive (evens out loud and quiet, distorts when high) and release (how quickly: long ones pump); left, right (output levels); fx1-fx4 (master effect encoders, which set_master_effect takes by name). Heard on the main mix alone (a take's main_mix_id, in 10-channel USB mode), never on stems or the tape, and nothing reads the values back. get_guide("effects") has how to listen, a setting to start from and what nobody has measured."""
    cfg = _cfg(); cfg.check("master")
    with _device(cfg) as f:
        return T.set_master(f, values)


@mcp.tool(annotations=RW)
def backup_tape(name: str = "tape", seconds: float | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Play the tape from the start and record every USB channel to the session's backups folder, then split into stems per track (and the main mix in 10-channel mode). Stops after `seconds`, or when the tape goes silent. Stems have the mixer's levels, pans and mutes and none of the master bus; the main mix has both."""
    cfg = _cfg(); cfg.check("transport")      # playing the tape is transport
    d = os.path.join(_sess_dir(cfg), "backups")
    base = new_id(name)

    def work(job):
        with _device(cfg, job) as f:
            _stage(job, "playing the tape into the Mac")
            res = T.capture_tape(f, os.path.join(d, base + "-all.wav"), seconds=seconds, cancel=_cancel(job))
        _stage(job, "splitting stems")
        res["stems"] = T.split_stems(res["path"], d, base)
        return res
    return _run_or_job("backup_tape", name, (seconds + 3.0) if seconds else 400.0, wait, work)


@mcp.tool(annotations=SETS)
def panic() -> str:
    """Silence the Field: whatever plays is stopped, a take or a background job too, then all notes off, the sustain pedal up and the pitch bend centred, on every channel."""
    try:
        cfg = _cfg()
    except ValueError:              # damaged settings stop everything else, but a note that hangs has to end
        cfg = Config()
    stopped = "".join(f"stopped {j.kind} '{j.name}'; " for j in JOBS.stop())
    with _device(cfg) as f:
        f.all_notes_off()
    return stopped + "all notes off, pedal up, pitch bend centred"


# ------------------------------------------------------------------ sequencers

@mcp.tool(annotations=RO)
def list_sequencers() -> list[dict[str, Any]]:
    """The Field's seven sequencers (arpeggio, endless, finger, hold, pattern, sketch, tombola): what each does, what fills it, its encoders and shift page, and what run_sequencer did with it on the real Field: "verified" when it drove it and caught its notes, else what it does instead, with the evidence. Selecting, enabling and setting one up is the human's work: human_steps <name>_setup. get_guide("sequencers") has the recipes."""
    return SQ.sequencer_catalog()


# ------------------------------------------------------------------ background jobs

@mcp.tool(annotations=RO)
def job_status(job_id: str) -> dict[str, Any]:
    """Progress of a background job, whichever tool returned its job_id: status running, done, failed or cancelled, the stage, seconds elapsed and remaining, and when done the full result the direct call would have returned. Poll every few seconds; do not send other device calls while it runs, they are refused as busy."""
    job = JOBS.get(job_id)
    if job is None:
        raise KeyError(f"no job {job_id!r}; list_jobs shows the recent ones")
    return job.snapshot()


@mcp.tool(annotations=RO)
def list_jobs() -> list[dict[str, Any]]:
    """Background jobs, running and recently finished, oldest first (without their results; job_status has those)."""
    return [{k: v for k, v in j.snapshot().items() if k not in ("result",)} for j in JOBS.all()]


@mcp.tool(annotations=RW)
def cancel_job(job_id: str) -> dict[str, Any]:
    """Stop a running background job between events: held notes are released, a tape recording is stopped, a seed capture keeps what it heard. Returns the job's status; poll job_status until it reads cancelled, or done when it finished first or was a seed capture."""
    job = JOBS.cancel(job_id)
    for _ in range(40):
        if job.done:
            break
        time.sleep(0.1)
    return job.snapshot()


# ------------------------------------------------------------------ seeds from the player

@mcp.tool(annotations=RW)
def capture_seed(wait_seconds: Annotated[float, Param(gt=0, le=600)] = 60.0, max_seconds: Annotated[float, Param(gt=0, le=600)] = 40.0, silence_seconds: Annotated[float, Param(gt=0, le=60)] = 4.0, name: str | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Listen while the human plays on the Field: returns the notes, detected chords and progression, key and tempo guesses, encoder moves (if transmitted), and the audio of what they played. Ask the human to play first, then call this. With the default waits it runs as a background job: poll job_status while the human plays (cancel_job ends the listening early and keeps what was heard)."""
    cfg = _cfg()

    def work(job):
        with _device(cfg, job) as f:
            _stage(job, "listening for the player")
            res = _capture_seed(f, wait_seconds, max_seconds, silence_seconds, cancel=_cancel(job))
        if not res.get("captured"):
            return res
        _stage(job, "saving")
        rec = res.pop("_recording", None)
        kept = _keep_take(cfg, rec, new_id(name or "seed"), res, folder="seeds")
        return {"id": kept["take_id"], **res, "wav": kept["wav"]}
    return _run_or_job("capture_seed", name or "seed", wait_seconds + max_seconds + 2.0, wait, work)


@mcp.tool(annotations=RO)
def list_seeds() -> list[dict[str, Any]]:
    """Seeds captured in this session."""
    cfg = _cfg(); d = os.path.join(_sess_dir(cfg), "seeds")
    out = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            j = read_json(os.path.join(d, f))
            out.append({"id": j.get("id"), "progression": j.get("progression"), "key_guesses": (j.get("key_guesses") or [])[:2], "tempo_guess": j.get("tempo_guess")})
    return out


@mcp.tool(annotations=RO)
def get_seed(seed_id: str) -> dict[str, Any]:
    """Everything captured for a seed."""
    cfg = _cfg(); path = _find(cfg, seed_id, ".json", ("seeds",))
    if path is None:
        raise FileNotFoundError(f"no seed {seed_id!r} in session {cfg.current_session}; list_seeds shows the ids")
    return read_json(path)


# ------------------------------------------------------------------ drums: patterns, kits, endless

def _fit_clock(score: Score, cfg: Config) -> tuple[Score, list[str]]:
    """A compiled drum or arrangement score, without the MIDI clock where that may not go out (clock_refusal), and what to tell
    the caller about it. Those documents cannot say send_clock=false themselves, and the notes play just as well without it."""
    refusal = clock_refusal(score, cfg)
    return (score.model_copy(update={"send_clock": False}), [f"the MIDI clock is left out: {refusal}"]) if refusal else (score, [])


def _parse_drums(pattern: dict[str, Any], kit_slot: int | None = None) -> tuple[DR.DrumDocument, dict[str, Any]]:
    """A pattern document read against the kit it will play on. Row names come from the document's own kit_map, else from
    the map saved for the drum slot (kit_slot, or the slot the bridge last knew about), else from the layout the factory
    kits share. The second value tells the caller which of the three it was ("names_from") and what to doubt ("warnings"):
    rows that rest on a guess, and rows on a key the player marked AVOID."""
    slot = kit_slot if kit_slot is not None else read_state().get("drum_slot")
    km, saved, doubt = _kit_map(int(slot)) if slot else (None, "", None)
    own = isinstance(pattern, dict) and pattern.get("kit_map") is not None
    known = "" if kit_slot is not None or not slot else "; that is the last slot the bridge knew about, so pass kit_slot if another kit is loaded"
    try:
        d = DR.parse_pattern(pattern, kit_map=None if own or km is None else km.for_patterns())
    except DR.UnknownInstrument as e:
        if own or km is None:
            raise
        raise ValueError(f"{e}. The names came from {saved}, which holds: {km.one_line()}{known}") from None
    rows = {(row.instrument, row.kit_name, row.note) for name in d.arrangement for row in d.patterns[name].rows.values()}
    warnings: list[str] = []
    if own:
        source = "the document's own kit_map"
    elif km is not None:
        source = saved + known
        warnings += [doubt] if doubt else []
    else:
        source = "the default layout of the factory kits, because " + (f"no map is saved for drum slot {slot}: soundcheck([\"drum {slot}\"]) makes one{known}" if slot
                                                                       else "the bridge does not know which kit is loaded: pass kit_slot")
        guesses = sorted((note, inst) for inst, role, note in rows if DR.DEFAULT_KIT_ROLES.get(role, {}).get("kit_dependent"))
        if guesses:
            warnings.append("guesses, listen before trusting them: " + ", ".join(f"{inst} on {drum_key_label(note)}" for note, inst in guesses)
                            + "; kits differ on these keys")
    if km is not None:
        avoided = km.avoided()
        for inst, _, note in sorted(rows):
            if note in avoided:
                warnings.append(f"{inst} plays {drum_key_label(note)}, which {saved} labels {avoided[note]!r}" + (known if own else ""))
    return d, {"names_from": source, "warnings": warnings}


def _ready_drums(cfg: Config, pattern: dict[str, Any], kit_slot: int | None) -> dict[str, Any]:
    """A drum grid document made ready to play: its score, whether to load the kit, and what the drum tools report about it."""
    d, kit = _parse_drums(pattern, kit_slot)
    load, barred = _loading(cfg, "drum", kit_slot)
    score, no_clock = _fit_clock(DR.compile_drums(d), cfg)
    summary = DR.summarize(d)
    summary["warnings"] = kit["warnings"] + no_clock + ([] if load or barred else [_NOT_LOADED]) + summary["warnings"]
    return {"names_from": kit["names_from"], "summary": summary, "grid": DR.render_grid(d), "problems": barred + validate(score, cfg, percussion=True), "score": score, "load": load}


@mcp.tool(annotations=RO)
def compile_drum_pattern(pattern: Pattern, kit_slot: Slot | None = None) -> dict[str, Any]:
    """Validate a drum grid document (see get_guide("drums")) and return its summary (with the key each row plays), an ASCII grid to double check, any problems against the session constraints, and the compiled score to pass to play or record_to_tape. Without a kit_map in the document the row names come from the map saved for drum slot kit_slot (default: the last one used); names_from says which, and warnings lists rows that rest on a guess or on a key the human marked AVOID."""
    ready = _ready_drums(_cfg(), pattern, kit_slot)
    return {**{k: v for k, v in ready.items() if k != "load"}, "score": ready["score"].model_dump()}


@mcp.tool(annotations=OVERWRITES)
def play_drums(pattern: Pattern, kit_slot: Slot | None = None, record: bool = True, to_tape: bool = False, track: ForTrack = None, bar: TapeBar = 1, layer: Layer = False, name: str | None = None, wait: bool | None = None,
               ready: Annotated[AcceptedElicitation[TapeReady] | Asked, Resolve(_tape_for_drums)] = None) -> dict[str, Any]:
    """Play a drum grid document on the loaded drum kit (or on drum slot kit_slot). Without a kit_map in the document the row names come from the map saved for that slot, and names_from says so. Hits are checked by onset, not pitch. With to_tape=true it goes onto the tape the way record_to_tape puts a part there. In guided mode the clock is left out when transport or the tempo is reserved for the human, and with sound select reserved the pattern plays on what is loaded."""
    cfg = _cfg()
    beat = _ready_drums(cfg, pattern, kit_slot)
    score, grid = beat["score"], beat["grid"]
    kit = {"names_from": beat["names_from"], "keys": beat["summary"]["keys"], "warnings": beat["summary"]["warnings"]}
    if beat["problems"]:
        return {"played": False, "problems": beat["problems"], "grid": grid, **kit}
    reel, track, stop = _before_tape(cfg, ready, score.seconds(), score.tempo, track, bar) if to_tape else (None, None, None)
    if stop:
        return {"played": False, **stop, "grid": grid}

    def work(job):
        kept, _ = _perform(cfg, job, score, name or ("drums-tape" if to_tape else "drums"), record=record, reel=reel, track=track, bar=bar, layer=layer,
                           sound=("drum", kit_slot), load=beat["load"], extra={"pattern": pattern})
        return {"played": True, "hits": len(score.notes), "grid": grid, "to_tape": to_tape, **kit, **kept}
    return _run_or_job("play_drums", name or "drums", _expected(score, tape=to_tape), wait, work)


@mcp.tool(annotations=SETS)
def describe_kit_key(slot: Slot, key: str | int | None = None, label: str | None = None, description: str | None = None, by_human: bool = False, role: str | None = None,
                     others_right: Annotated[bool, Param(description="the human has gone through the whole kit: the keys they did not correct are what they are called now, and those names count as theirs from then on")] = False) -> dict[str, Any]:
    """Annotate one key of a drum slot's map: key is a MIDI number (53-76) or the Field's key name (F2 ... E4); label is free text (shaker, brush, fx, rim, tom ...), description your words about it, role optionally binds a role name (BD, SN, CH, OH, SH, CL, RS, CB, CY, RD, LT, MT, HT or your own) to this key and keeps it there. The other roles are worked out again from the labels; a label that starts with AVOID takes the key out of every role, and a pattern that still plays it gets a warning. Set by_human=true when the human gave the label so it outranks the classifier's and a model's. After the human has listened to the whole kit, correct the keys they named, then confirm the rest with others_right=true."""
    if key is None and not others_right:
        raise ValueError("name a key, or say others_right=true when the human has confirmed the names of all others")
    with OWN_FILES:
        km, _, doubt = _kit_map(slot)
        if km is None:
            raise FileNotFoundError(f"no kit map saved for drum slot {slot}; soundcheck([\"drum {slot}\"]) makes one")
        if doubt:
            raise ValueError(f"these names would go onto the wrong kit: {doubt}")
        bound, midi = km.bound_roles(), None if key is None else DR.key_to_midi(key)
        if midi is not None:
            if not DR.DRUM_FIRST_NOTE <= midi <= DR.DRUM_LAST_NOTE:
                raise ValueError(f"key must be MIDI {DR.DRUM_FIRST_NOTE}-{DR.DRUM_LAST_NOTE} (Field F2 to E4)")
            kk = km.keys.setdefault(midi, KT.KitKey(midi=midi, field_name=KT.field_key_name(midi)))
            if label:
                kk.audio_label = kk.label if kk.standing == 0 else kk.audio_label
                kk.label, kk.source, kk.confidence = label, *(("human", 1.0) if by_human or others_right else ("model", None))
            if description and (by_human or others_right):
                kk.notes = description
            elif description:
                kk.extra["pilot"] = description
            if role:
                if KT.is_avoided(kk.label) and not KT.is_avoided(role):
                    raise ValueError(f"{drum_key_label(midi)} is marked {kk.label!r}, so it serves no role; give it another label first")
                bound[DR.kit_role(role)] = midi
        others = [k for m, k in km.keys.items() if others_right and m != midi and not k.human and k.label != KT.UNSURE]
        for k in others:
            k.audio_label = k.label if k.standing == 0 else k.audio_label
            k.source, k.confidence = "human", 1.0
        km.set_roles(bound)
        path = KT.save_kit_map(HOME, slot, km, keep_names=not (by_human or others_right))
        saved = KT.load_kit_map_file(path)                # what the file holds: a human label already saved outranks the model's
    out: dict[str, Any] = {"saved": path, "roles": saved.roles, **({"confirmed": len(others)} if others_right else {})}
    if midi is not None:
        sk = saved.keys[midi]
        out["key"] = {"midi": midi, "field_name": sk.field_name, "label": sk.label, "notes": sk.notes, "source": sk.source}
        if label and sk.label != label:
            out["note"] = f"the human label {sk.label!r} already saved for this key outranks {label!r}; pass by_human=true to replace it"
    return out


# ------------------------------------------------------------------ what the Field is set to

@mcp.tool(annotations=SETS)
def set_device_state(mode: Kind | None = None, synth_slot: Slot | None = None, drum_slot: Slot | None = None, tempo_bpm: float | None = None, note: str | None = None, master_fx: FxType | None = None) -> dict[str, Any]:
    """Tell the bridge what the human changed by hand on the Field: mode synth/drum, the sound key in use, the master effect type, or the tempo when get_status could not read it. The Field says nothing when these change, so this is how the bridge knows; get_status shows the lot. In guided mode the session's key goes on applying after mode="drum": only drum patterns, and a kit the bridge loaded itself, are free of it."""
    told = {"mode": mode, "synth_slot": synth_slot, "drum_slot": drum_slot, "tempo_bpm": tempo_bpm, "note": note, "master_fx": master_fx}
    return update_state(**{k: v for k, v in told.items() if v is not None}, source="human")


@mcp.tool(annotations=RW)
def detect_mode() -> dict[str, Any]:
    """Guess by ear whether the Field is in synth or drum mode: plays two adjacent keys briefly and compares them. A synth answers with the same timbre a semitone apart and sustains while held; a drum kit answers with unrelated sounds that decay on their own. Audible, about two seconds. The guess is recorded in the state as source detected."""
    cfg = _cfg()
    with _device(cfg) as f:
        with f.recorder() as rec:
            time.sleep(0.3)
            starts = [strike(f, rec, [n], 100, 0.5, 0.5)[0] for n in (60, 61)]
    r = rec.stop()
    if r.live_pair is None:
        return {"mode_guess": None, "confidence": 0.0, "evidence": SILENT}
    sr, x = r.samplerate, r.mono
    feats = []
    for n, s in zip((60, 61), starts):
        seg = x[s: s + int(0.5 * sr)]
        t, lev = an.envelope_db(seg, sr, 10.0)
        pk = float(lev.max()) if len(lev) else -120.0
        late = float(lev[int(len(lev) * 0.7):].mean()) if len(lev) > 10 else -120.0
        body = seg[int(0.08 * sr): int(0.45 * sr)]
        prom = an.note_prominence(body, sr, [n], harmonics=2)[n] if len(body) > 2048 else -60.0
        feats.append({"note": n, "peak_db": round(pk, 1), "sustain_drop_db": round(pk - late, 1), "pitch_prominence_db": round(prom, 1), "centroid_hz": an.brightness(body, sr)["median"]})
    a, b = feats
    pitched = a["pitch_prominence_db"] >= 12 and b["pitch_prominence_db"] >= 12
    sustains = a["sustain_drop_db"] < 12 and b["sustain_drop_db"] < 12
    similar = a["centroid_hz"] and b["centroid_hz"] and 0.6 < a["centroid_hz"] / max(1, b["centroid_hz"]) < 1.7
    score = (1 if pitched else 0) + (1 if sustains else 0) + (1 if similar else 0)
    guess = "synth" if score >= 2 else "drum"
    conf = round({3: 0.9, 2: 0.7, 1: 0.7, 0: 0.9}[score], 2)
    update_state(mode=guess, source="detected")
    return {"mode_guess": guess, "confidence": conf, "evidence": {"both_keys_pitched_at_their_note": pitched, "both_sustain_while_held": sustains, "similar_timbre": similar, "keys": feats},
            "note": "an audible guess, not a reading: the Field does not say which mode it is in"}


# ------------------------------------------------------------------ speech into the vocoder

@mcp.tool(annotations=RO)
def list_voices(language: str | None = None) -> list[dict[str, str]]:
    """Voices the Mac's built-in speech engine offers for speak_through_vocoder and stream_to_tape (offline). There can be close to 200, so name a language like "en", or "en_GB" for one country's."""
    return SP.available_voices(language)


def _ready_words(cfg: Config, slot: int | None, text: str | None, lines: list[dict[str, Any]] | None, chords: list[list[str | int]] | None, beats_per_chord: float, tempo: float,
                 voice: str | None, rate: int | None, send_clock: bool, min_beats: float | None, velocity: int = 100, hold_chords: bool = True) -> dict[str, Any]:
    """What speak_through_vocoder is to play: the words, spoken and laid on the beat grid, and the chords held under them as a
    score. "problems" holds what stands in its way; those that show without speaking come first, and alone."""
    problems = _loading(cfg, "synth", slot)[1] if slot is not None else []
    lines = [ln for ln in lines or [{"beat": 0.0, "text": text}] if str(ln.get("text") or "").strip()]
    if not lines:
        raise ValueError("give text or lines")
    chords = chords or [["C3", "G3", "C4", "E4"], ["A2", "E3", "A3", "C4"]]
    once = [{"start": i, "duration": 1, "pitch": p} for i, chord in enumerate(chords) for p in chord]
    problems += validate(Score(tempo=tempo, notes=once, send_clock=send_clock), cfg)
    if problems:
        return {"problems": problems}
    spoken: list[dict[str, Any]] = []
    pieces: list[tuple[float, np.ndarray]] = []
    for i, ln in enumerate(lines):
        words = str(ln["text"]).strip()
        start_s = float(ln["seconds"]) if ln.get("seconds") is not None else float(ln.get("beat", 0.0)) * 60.0 / tempo
        if start_s < 0:
            raise ValueError(f"line {i} ({words!r}) starts before beat 0")
        audio = SP.speak(words, voice, rate) / np.float32(32768)
        spoken.append({"line": i, "text": words, "beat": round(start_s * tempo / 60.0, 3), "start_s": round(start_s, 3), "seconds": round(len(audio) / SP.RATE, 2), "voice": voice or "default"})
        pieces.append((start_s, audio))
    end_s = max(start_s + len(audio) / SP.RATE for start_s, audio in pieces)
    total_beats = max((end_s + 0.4) * tempo / 60.0, float(min_beats or 0.0))
    speech = np.zeros(int((total_beats * 60.0 / tempo + 1.0) * SP.RATE), np.float32)
    for start_s, audio in pieces:
        k = int(start_s * SP.RATE)
        speech[k: k + len(audio)] += audio
    speech *= min(1.0, 0.98 / max(1e-9, float(np.abs(speech).max())))
    held: list[list[Any]] = []                      # [start beat, beats, chord]
    for i in range(int(np.ceil(total_beats / beats_per_chord - 1e-6))):
        beat, chord = i * beats_per_chord, list(chords[i % len(chords)])
        lasts = min(beats_per_chord, total_beats - beat)
        if hold_chords and held and held[-1][2] == chord:
            held[-1][1] += lasts
        else:
            held.append([beat, lasts, chord])
    notes = [{"start": round(beat, 4), "duration": round(lasts, 4), "pitch": p, "velocity": velocity} for beat, lasts, chord in held for p in chord]
    score = Score(tempo=tempo, notes=notes, tail_seconds=1.0, send_clock=send_clock)
    return {"problems": validate(score, cfg), "score": score, "speech": speech, "lines": spoken, "chords": held}


@mcp.tool(annotations=OVERWRITES)
def speak_through_vocoder(text: str | None = None, lines: list[dict[str, Any]] | None = None, chords: list[list[str | int]] | None = None,
                          beats_per_chord: Annotated[float, Param(gt=0)] = 2.0, tempo: Annotated[float, Param(ge=20, le=300)] = 90.0,
                          voice: str | None = None, rate: int | None = None, slot: Slot | None = None, speech_gain_db: float = 0.0, velocity: Velocity = 100, record: bool = True,
                          name: str | None = None, hold_chords: bool = True, send_clock: bool = False, to_tape: bool = False, track: ForTrack = None, bar: TapeBar = 1, layer: Layer = False, min_beats: float | None = None, input_latency_ms: float = 100.0,
                          wait: bool | None = None, ready: Annotated[AcceptedElicitation[TapeReady] | Asked, Resolve(_tape_for_words)] = None) -> dict[str, Any]:
    """Speak words through the Field's vocoder: the Mac synthesises them offline and streams them into the Field's USB input as the modulator while the bridge holds carrier chords over MIDI, and records the result. The human must first load a vocoder preset (slot, or already loaded), set the input source to usb audio and switch the input on (human_steps vocoder_setup). Words: `text` (one line at beat 0) or `lines`, a list of {"beat": b, "text": "..."} (or {"seconds": s, ...}) placed on the score's beat grid, with [[slnc 400]] for a pause inside a line. Chords: lists of note names cycled every beats_per_chord over the whole length (the last word's end, or min_beats if longer); with hold_chords a repeated chord is held rather than re-struck and the last chord holds to the end. send_clock sends CC 80 tempo and MIDI clock like play; to_tape puts it onto the tape the way record_to_tape does. Recipe measured on this Field: input at middle gain; waveform 0, formant 64, bands 120, mix 0 (mix only blends in the dry voice); a 3-4 note carrier with a low note around Bb2-F3, velocity about 90. The result carries an STOI intelligibility score (0.75 is clear, below 0.5 is mush) and on_beat_error_ms, how late the words arrived against their beats after the Mac-to-Field latency (input_latency_ms; measured 100 ms through the vocoder, 200 ms on the dry input path) was compensated. Longer speech runs as a job."""
    import soundfile as sf
    cfg = _cfg()
    words = _ready_words(cfg, slot, text, lines, chords, beats_per_chord, tempo, voice, rate, send_clock, min_beats, velocity, hold_chords)
    if words["problems"]:
        return {"spoken": False, "problems": words["problems"]}
    score, speech, spoken, held = (words[k] for k in ("score", "speech", "lines", "chords"))
    reel, track, stop = _before_tape(cfg, ready, score.seconds(), score.tempo, track, bar) if to_tape else (None, None, None)
    if stop:
        return {"spoken": False, **stop}
    wav = os.path.join(_sess_dir(cfg), "speech", new_id(name or "speech") + ".wav")
    sf.write(wav, speech, SP.RATE, subtype="FLOAT")
    pre_roll_s = 0.5                               # recorded before beat 0
    lead_s = max(0.0, pre_roll_s - float(input_latency_ms) / 1000.0)   # send the speech early by the Mac-to-Field latency
    playback = np.concatenate([np.zeros(int(lead_s * SP.RATE), np.float32), speech])[:, None]
    gain = 10 ** (speech_gain_db / 20.0)
    full_text = " / ".join(ln["text"] for ln in spoken)

    def work(job):
        kept, res = _perform(cfg, job, score, name or ("vocoder-tape" if to_tape else "vocoder"), kind="vocoder", record=record, reel=reel, track=track, bar=bar, layer=layer,
                             begins=min(ln["start_s"] for ln in spoken),         # a vocoder is silent until somebody speaks
                             sound=("synth", slot) if slot is not None else None, extra={"text": full_text, "lines": spoken, "speech_wav": wav},
                             playback=playback, playback_gain=gain, pre_roll=pre_roll_s)
        out: dict[str, Any] = {"spoken": True, "lines": spoken, "speech_wav": wav, "chords": [chord for _, _, chord in held],
                               "chord_beats": [[round(beat, 3), round(lasts, 3)] for beat, lasts, _ in held], "to_tape": to_tape, "clock": send_clock, **kept}
        if not record:
            return out
        out["analysis"] = {k: v for k, v in res.analysis.items() if k != "notes"}
        r = res.recording
        words_heard = False
        if r is not None and r.live_pair:
            try:
                fit = out["intelligibility"] = an.speech_intelligibility(speech, SP.RATE, r.pair(), r.samplerate)
                if fit["lag_ms"] is None:                   # a take too short to tell
                    words_heard = True
                elif fit["envelope_match"] >= an.FOLLOWS:
                    begin = res.t_score_start_sample or 0   # the recording starts before beat 0, the speech buffer at beat 0
                    late_ms = fit["lag_ms"] - begin / r.samplerate * 1000.0
                    held_s = sum(lasts for _, lasts, _ in held) * 60.0 / tempo
                    drop = an.pause_drop_db(speech[: int(held_s * SP.RATE)], SP.RATE, r.mono[: begin + int(held_s * r.samplerate)], r.samplerate, fit["lag_ms"] / 1000.0)
                    if abs(late_ms) < 400 and (drop is None or drop >= 10.0):
                        words_heard, out["on_beat_error_ms"] = True, round(late_ms, 0)
            except Exception as e:                 # a missing score never hides the take
                out["intelligibility"] = {"stoi": None, "error": f"{type(e).__name__}: {e}"}
        if not words_heard:
            out["hint"] = "the words are not in what came back: no vocoder preset is loaded, or the Field's input is off or not on usb audio. " + human_steps("vocoder_setup")
        return out
    return _run_or_job("speak_through_vocoder", name or "vocoder", _expected(score, extra=3.0, tape=to_tape), wait, work)


def _check_input(cfg: Config, start: str, wav_path: str | None, text: str | None, voice: str | None, rate: int | None) -> float:
    """How many seconds of audio stream_to_tape has to send. Raises when it cannot go ahead: tape play is reserved for the human,
    there is nothing to send, the file is no audio, or guided mode allows no take as long as this."""
    import soundfile as sf
    if start == "play":
        cfg.check("transport")      # the tape stop at the end is a safety action and always sent
    if text and text.strip():
        seconds = len(SP.speak(text, voice, rate)) / SP.RATE
    elif wav_path and os.path.exists(_confine(wav_path)):
        seconds = sf.info(_confine(wav_path)).duration
    else:
        raise FileNotFoundError("give wav_path (an existing WAV) or text")
    if seconds > 600:
        raise ValueError(f"{seconds:.0f} s of audio is more than one take can be: 600 s at most")
    longest = cfg.constraints.max_take_seconds
    if cfg.guided() and seconds > longest:
        raise PermissionError(f"guided mode: {seconds:.0f} s of audio is longer than a take may be (constraint max_take_seconds={longest:g})")
    return seconds


@mcp.tool(annotations=OVERWRITES)
def stream_to_tape(wav_path: str | None = None, text: str | None = None, voice: str | None = None, rate: int | None = None, gain_db: float = 0.0, start: Literal["record", "now", "play"] = "record",
                   track: ForTrack = None, bar: TapeBar = 1, layer: Layer = False, count_in_beats: float = 4.0, tempo: float | None = None, record: bool = True, name: str | None = None, wait: bool | None = None,
                   ready: Annotated[AcceptedElicitation[InputReady] | Asked, Resolve(_ask_input_ready)] = None) -> dict[str, Any]:
    """Put audio from the Mac onto the Field's tape dry, with no vocoder, and in stereo when it is: a WAV (a finished song or one of its stems, any vocal, a rendered voice, a sample; under OP_BRIDGE_HOME only when the server is confined) or `text` the Mac speaks is streamed into the Field's USB input while the tape records; no notes are played. The human switches the input on: usb audio, and the input key pressed while in tape mode (human_steps input_to_tape; a client that shows forms asks for it inside this call). An input switched on from the input screen or synth mode feeds only the vocoder and the sampler. With start="record" the bridge first sends a quiet chirp through the input and records nothing when it is not heard. Then it winds the tape, records on the selected track like record_to_tape, sends the audio so much earlier that its first sample is on the tape at `bar` (on bar 1, where the tape only begins, 0.3 s after it: starts_on_tape_at_s), and stops; on_tape says whether it is there. A song goes on as up to four stems of one length that together are the mix: one call for each with the same bar, from bar 2 on, at the song's tempo (set_tempo), and the human presses T1 to T4 between the calls; the stems then lie within a millisecond of each other. That takes firmware 1.7.6 and the Field's clock; without them, or with start="now", the human starts the recording (record held, play pressed) right before the call, and the audio streams at once. start="play" rehearses it against what is on the tape: it sends tape play, waits count_in_beats at `tempo` (default: the Field's) and streams. The USB return is kept as a take with the level heard and, for what streams at once, the lag between sent and heard audio, about 200 ms (speech_intelligibility on it gives STOI for spoken material; 0.94 was measured). Another dry route: a sampler preset authored from the WAV (6 s), installed and played onto the tape."""
    import soundfile as sf
    cfg = _cfg()
    seconds = _check_input(cfg, start, wav_path, text, voice, rate)
    declined = _declined(ready, "ready")
    reel, track, stop = _before_tape(cfg, ready, seconds + 0.3, None, track, bar) if start == "record" else (Reel("the human started it"), track, {"aborted": declined} if declined else None)
    if stop:
        return {"streamed": False, **stop}
    rolls = not reel.by_hand
    d, spoken = _sess_dir(cfg), None
    if text and text.strip():
        src = os.path.join(d, "speech", new_id(name or "speech") + ".wav")
        spoken = SP.synthesize(text, src, voice=voice, rate=rate)
    else:
        src = _confine(wav_path)
    audio, ssr = sf.read(src, dtype="float32", always_2d=True)
    audio = audio[:, :2] if audio.shape[1] > 1 else np.repeat(audio, 2, axis=1)     # both sides, as they are
    bpm = float((None if rolls else tempo) or read_state().get("tempo_bpm") or 120.0)          # the bars of the tape are the Field's
    bar_s, before = 240.0 / bpm, min(bar - 1, 1)        # it records from the bar before on, so that the first sound has time to arrive
    arrives = 0.0 if before else 0.3                    # seconds after the bar's beginning; when a tape has only begun to run, nothing can be there yet
    count_in_s = float(count_in_beats) * 60.0 / bpm if start == "play" else 0.0
    lead_s = 0.3 + count_in_s + (0.05 if start == "play" else 0.0)
    total_s = (2.0 + before * bar_s + arrives if rolls else lead_s) + len(audio) / ssr + 0.3

    def work(job):
        with _device(cfg, job) as f:
            rate = int(f.audio["samplerate"]) if f.audio else int(ssr)      # with no audio device the recorder below says so
            sent = an.resample(audio, ssr, rate).astype(np.float32)
            lead = int(lead_s * rate)
            taped: dict[str, Any] = {}
            with _on_tape(f, reel, bar) if start != "play" else contextlib.nullcontext():
                if rolls:
                    on = _right_track(f, track, job)
                    loud = np.abs(sent).max(axis=1)
                    sounds = np.flatnonzero(loud > 0.01 * loud.max(initial=0.0))        # a voice cut out of a song may come in late
                    silent = int(sounds[0]) / rate if len(sounds) else 0.0
                    place = T.Place(bar, 60.0 / bpm, arrives + silent, arrives + len(sent) / rate)
                    over = _free_place(f, place, on, layer, job)
                    f.wind(bar - before)
                with (f.ear() if rolls else contextlib.nullcontext()) as ear:
                    if rolls:
                        ear.wait()              # what it says about the start counts to the millisecond
                    with f.duplex_recorder(np.zeros((1, 2), np.float32) if rolls else np.concatenate([np.zeros((lead, 2), np.float32), sent]), gain=10 ** (gain_db / 20.0)) as rec:
                        try:
                            end = time.perf_counter() + total_s + 0.2
                            time.sleep(0.3)
                            if start == "play":
                                rec.mark("play")
                                f.cc("tape_play", 127)
                            elif rolls:
                                _stage(job, "listening whether the input is on")
                                answer = T.input_answers(rec, _cancel(job))
                                if answer is None:
                                    raise RuntimeError("the Field does not hear the Mac: its input is off, or not on usb audio. Nothing was recorded. " + human_steps("input_to_tape"))
                                if answer[0] / rate > before * bar_s + arrives - 0.06:
                                    raise RuntimeError(f"the Mac's audio takes {answer[0] / rate * 1000:.0f} ms into the Field, too long to be there at bar {bar}. Nothing was recorded: begin at bar 2 or later")
                                jobs_check(_cancel(job))
                                began = f.roll(ear, record=True)
                                began = rec.mark("tape") + int((began - time.perf_counter()) * rate)
                                lead = began + int((before * bar_s + arrives) * rate) - answer[0]     # sent so much earlier as it needs to get there
                                rec.cue(sent, lead)
                                end = time.perf_counter() + (lead + answer[0] + len(sent) - rec.sent) / rate + 0.3
                            else:
                                f.recording_since = time.perf_counter()
                            _stage(job, "streaming into the Field's input")
                            sleep_until(end, _cancel(job))
                        finally:
                            f.cc("tape_stop", 127)
            r = rec.stop()
            if rolls:
                r.live_pair = MAIN_MIX              # where the input is heard, while the track that records it stays silent
                took = Recording(np.concatenate([np.zeros((rate, 2), np.float32), sent]), rate)
                pair = usb_layout(r.audio.shape[1]).get(f"track{on}", MAIN_MIX)
                taped = {"tape_track": on, **({} if on else {"track_not_seen": _TRACK_NOT_SEEN}), "bar": bar, "starts_on_tape_at_s": round((bar - 1) * bar_s + arrives, 3),
                         "input": {"delay_ms": round(answer[0] / rate * 1000, 1), "gain_db": round(20 * math.log10(answer[1]), 1)},
                         "on_tape": _found_on_tape(f, job, took, int((1.0 - arrives) * rate), place, over, pair)}
        r.marks.append(("audio_start", lead))           # the stream plays and records from the same first sample on
        out: dict[str, Any] = {"streamed": True, "source_wav": src, "seconds": round(len(audio) / ssr, 2), "count_in_seconds": round(count_in_s, 2), "tempo_bpm": bpm, "start": start,
                               "audio_started_at_s": round(lead / rate, 3), **taped}
        if start == "record" and not rolls:
            out["started_by_hand"] = reel.by_hand
        if spoken:
            out["speech"] = spoken
        if not record:
            return out
        _stage(job, "analysing")
        if r.live_pair:                                 # something sounded. The input is heard on the main mix alone, together with the takes that play along
            r.live_pair = MAIN_MIX
        analysis: dict[str, Any] = {"live_usb_channels": list(r.live_pair) if r.live_pair else None}
        if r.live_pair:
            heard = an.beside(r.pair(), [r.pair(pair) for pair in sounding_tracks(r.audio).values()])[max(0, lead):]
            analysis.update({"peak_db": round(an.peak_db(heard), 1), "rms_db": round(an.rms_db(heard), 1)})
        if r.live_pair and not rolls:
            try:
                analysis["alignment"] = an.speech_intelligibility(sent.mean(axis=1), rate, heard, rate)
            except Exception as e:
                analysis["alignment"] = {"error": f"{type(e).__name__}: {e}"}
            if analysis["rms_db"] < -80 or analysis["alignment"].get("envelope_match", 1.0) < an.FOLLOWS:
                analysis["hint"] = ("what came back does not follow what was sent, so the stream was most likely not heard and is not on the tape: the input is off or not on "
                                    "usb audio, and another sound was still ringing. " + human_steps("input_to_tape"))
        elif not r.live_pair:
            analysis["hint"] = "nothing came back: the input is off, not on usb audio, or no track is selected"
        return {**out, **_keep_take(cfg, r, new_id(name or "input-tape"), {"kind": "input", "source_wav": src, "speech_wav": src, "analysis": analysis, **{k: out[k] for k in taped}})}
    return _run_or_job("stream_to_tape", name or "input-tape", total_s + (12.0 if rolls else 3.0), wait, work)


@mcp.tool(annotations=RW)
def probe_usb_input(seconds: Seconds = 1.5, gain_db: float = -12.0) -> dict[str, Any]:
    """Send a test tone from the Mac into the Field's USB input and listen for it coming back dry. That only happens when the input is monitored: source usb audio, and the input key switched on while the Field is in tape mode, the setting stream_to_tape needs. Silence does not mean the vocoder cannot hear the Mac: an input switched on from synth mode feeds the vocoder and sampler without being heard itself, so test that with a short speak_through_vocoder. Nothing plays over MIDI."""
    import soundfile as sf
    cfg = _cfg()
    d = _sess_dir(cfg)
    with _device(cfg) as f:
        sr = int(f.audio["samplerate"]) if f.audio else 44100         # with no audio device the recorder below says so
        t = np.arange(int(seconds * sr)) / sr
        tone = (0.5 * np.sin(2 * np.pi * 440.0 * t) * np.minimum(1.0, t * 20) * np.minimum(1.0, (seconds - t) * 20)).astype(np.float32)
        sf.write(os.path.join(d, "speech", "probe-tone.wav"), tone, sr)
        s = int(0.3 * sr)                                             # the playback starts with the recording's first sample
        with f.duplex_recorder(np.concatenate([np.zeros(s, np.float32), tone]), gain=10 ** (gain_db / 20.0)) as rec:
            time.sleep(0.3 + seconds + 0.6)
    r = rec.stop()
    seg = r.audio[s:]                                                 # to the end: the tone comes back some 200 ms late
    levels = [round(an.rms_db(seg[:, c]), 1) for c in range(seg.shape[1])]
    heard = [c + 1 for c, lv in enumerate(levels) if lv > -60]
    prom = an.note_prominence(seg[:, heard[0] - 1] if heard else seg[:, 0], r.samplerate, [69], harmonics=1)[69] if len(seg) > 4096 else -60
    monitored = bool(heard) and prom > 15
    return {"input_monitored": monitored, "tone_heard_on_usb_channels": heard, "levels_db": levels, "a4_prominence_db": round(float(prom), 1),
            "verdict": "the Field plays its USB input back dry: stream_to_tape can record it" if monitored else
                       "the tone did not come back. For stream_to_tape: hold shift and press input, choose usb audio, then press tape and press input so it is on in tape mode. "
                       "For the vocoder this says nothing: try a short speak_through_vocoder"}


# ------------------------------------------------------------------ sound profiles, range guarding, the sound index, search, arrangement

def _range(kind: str, slot: int) -> tuple[int, int, str]:
    """The lowest and the highest note that work on the sound in a slot, and how that is known."""
    if kind == "drum":
        return DR.DRUM_FIRST_NOTE, DR.DRUM_LAST_NOTE, "the keys of a kit"
    card, _ = LB.card_in(LB.load(HOME), f"synth {slot}")
    if card and card.get("check"):
        return *SC.playable(card["check"]), "by its soundcheck"
    root = (card or {}).get("file", {}).get("root")
    if root:
        midi = pitch_to_midi(root)
        return max(SO.AUDIBLE_LOW, midi - SO.SAMPLER_SPAN), min(SO.AUDIBLE_HIGH, midi + SO.SAMPLER_SPAN), f"an octave around {root}, the root of its sample"
    return SO.AUDIBLE_LOW, SO.AUDIBLE_HIGH, "nothing is known of this sound yet"


def _into_range(score: Score, sound: dict[str, Any] | None, auto_transpose: bool) -> tuple[Score, list[str]]:
    """A part moved by octaves into the range of its sound, when that is allowed and it has to be, and in words what was moved or
    does not fit."""
    if not sound or not sound.get("slot") or not score.notes:
        return score, []
    kind, slot = sound.get("kind", "synth"), int(sound["slot"])
    low, high, why = _range(kind, slot)
    label = drum_key_label if kind == "drum" else midi_to_name
    midis, reach = [n.midi for n in score.notes], f"{label(low)} to {label(high)} ({why})"
    if all(low <= m <= high for m in midis):
        return score, []
    said, shift = [], SO.octaves_into(midis, low, high) if auto_transpose and kind == "synth" else 0
    if shift:
        score = Score.model_validate({**(d := score.model_dump()), "notes": [{**n, "pitch": pitch_to_midi(n["pitch"]) + shift} for n in d["notes"]]})
        said.append(f"moved {abs(shift) // 12} octave{'s' if abs(shift) > 12 else ''} {'up' if shift > 0 else 'down'} into the range of {kind} {slot}, {reach}")
    outside = sorted({m + shift for m in midis if not low <= m + shift <= high}) if "soundcheck" not in why else []           # of a checked sound _fit says why
    return score, said + ([f"{', '.join(map(label, outside))} lie outside the range of {kind} {slot}, {reach}"] if outside else [])


def _pick(cfg: Config, job: Job | None, clips: list[np.ndarray], sr: int, want: str) -> list[dict[str, Any]]:
    """Let Gemini hear sounds one after the other, all equally loud, and say of each what it is like and how near it comes to a wish."""
    import soundfile as sf
    folder = os.path.join(_sess_dir(cfg), "reviews")
    os.makedirs(folder, exist_ok=True)
    asked = []
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for first in range(0, len(clips), HE.PICK_AT_ONCE):
            some = clips[first: first + HE.PICK_AT_ONCE]
            sheet = np.zeros((int((1 + HE.PICK_EVERY * len(some)) * sr), 1), np.float32)
            for i, clip in enumerate(some):
                x = clip.mean(axis=1)
                at, fade = int((1 + HE.PICK_EVERY * i) * sr), min(len(x), int(0.05 * sr))
                x[-fade:] *= np.linspace(1.0, 0.0, fade)
                sheet[at: at + len(x), 0] = 0.5 * x / (np.abs(x).max() + 1e-9)
            wav = os.path.join(folder, new_id("rolls") + f"-{first + 1}.wav")
            sf.write(wav, sheet, sr, subtype="FLOAT")
            asked.append(pool.submit(_ask_model, cfg, job, wav, HE.pick_question(want, len(some)), None))
        reviews = [_outcome(a, job) for a in asked]
    out: list[dict[str, Any]] = []
    for review in reviews:
        if not review.get("answer"):
            raise RuntimeError(review["assessment"])
        out += [{"fit": max(0, min(10, x["fit"])), "heard": x["heard"]} for x in review["answer"]["sounds"]]
    return out


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True))
def sound_search(slot: Annotated[str, Param(description='the synth slot whose sound is to be randomized, like "synth 5"')], want: str, name: Annotated[str, Param(description="what the best rolls are called in the library, like \"dusk bass\": the second is \"dusk bass 2\"")], iterations: Annotated[int, Param(ge=2, le=16)] = 6,
                 keep: Annotated[int, Param(ge=1, le=4, description="how many of the best go into the library")] = 2, note: str | None = None, seconds: Annotated[float, Param(gt=0, le=1.5, description="how long the note is held")] = 1.0,
                 hear: Annotated[bool | None, Param(description="whether Google's Gemini listens to the rolls and picks. Without it: when the human has saved a key. false: nothing is sent to Google, and rules pick by what was measured")] = None, wait: bool | None = None) -> dict[str, Any]:
    """Let the Field make up sounds and keep the best: it randomizes the sound in a synth slot (CC 62) again and again, each roll is played and read off the Field, and Gemini listens to them all and says how near each comes to `want`, in the human's words (for example "a round bass for a slow dub track"); about one cent. A roll keeps the engine, so choose a slot whose engine can do it, or load one with load_sounds first. The best rolls go into the library, and the slot gets back the sound it held, with every knob as it stood. Most rolls come out as plucks; the attack, decay, sustain and release of set_parameters make pads and basses of them. load_sounds puts a kept one into any slot. The right one is usually among the first two, so keep two and compare them. Runs as a job; the Field changes between its connect screen and its sounds meanwhile."""
    cfg = _cfg(); cfg.check("sound_select")
    place = _for_design(cfg, slot)
    if hear:
        GE.api_key(HOME)
    listening = hear is not False and GE.status(HOME)["configured"]

    def work(job):
        rolls: list[dict[str, Any]] = []
        clips: dict[int, np.ndarray] = {}
        with _sound_put_back(cfg, job):
            _stage(job, "reading the slot")
            with _files(cfg, job) as files, OWN_FILES:
                known = LB.load(HOME)
                LB.make_room(HOME, known, files, [place], {})               # what the slot holds is safe
                LB.save(HOME, known)
            held = LB.card_in(known, place)[0]
            if held is None:
                raise ValueError(f"{place} is empty")
            m = pitch_to_midi(note) if note else _centre(held)
            base = P.read_preset(LB.file_of(HOME, held))
            own = _owe(place, held["id"])
            try:
                for i in range(1, iterations + 1):
                    jobs_check(_cancel(job))
                    _stage(job, f"roll {i} of {iterations}")
                    with _device(cfg, job) as f:
                        _load(f, *_split(place))
                        f.cc("randomize", 127); time.sleep(0.25)
                        with f.recorder() as rec:
                            time.sleep(0.25)
                            on, off = strike(f, rec, [m], 100, seconds, 1.2)
                    r = rec.stop()
                    if r.live_pair is None:
                        rolls.append({"roll": i, "silent": True}); continue
                    clips[i] = r.pair()[on: on + int((HE.PICK_EVERY - 0.3) * r.samplerate)]
                    sound = SO.characterize(r.pair(), r.samplerate, on, off, m); deep = sound.pop("features")
                    with _files(cfg, job) as files:
                        settings = LB.settings_in(files, place)
                    rolls.append({"roll": i, **sound, "peak_db": deep["peak_db"], "settings": settings})
            finally:
                _give_back(cfg, place, own)
        heard, why = [], None
        if listening and clips:
            try:
                heard = _pick(cfg, job, list(clips.values()), r.samplerate, want)
            except (ValueError, OSError, RuntimeError) as e:
                why = f"Gemini did not answer ({e}), so rules picked by what was measured"
        sounding = [x for x in rolls if not x.get("silent")]
        for x, said in zip(sounding, heard):
            x.update(said)
        ranked = sorted(((x["fit"], x) for x in sounding), key=lambda x: -x[0]) if heard else SO.local_rank(sounding, want)
        kept = []
        with OWN_FILES:
            known = LB.load(HOME)
            for score, roll in ranked[:keep]:
                card = LB.add(HOME, known, P.preset_bytes(P.PresetFile(base.form_type, base.chunks, {**roll["settings"], "name": P.normalize_preset_name(name)[0]})), name, LB.MADE_HERE)
                LB.say(card, f"a random roll of {held['id']}, chosen for: {want}" + (f". Heard as: {roll['heard']}" if heard else ""), False)
                kept.append({"sound": card["id"], "roll": roll["roll"], **({"fit": f"{score} of 10", "heard": roll["heard"]} if heard else {"score": round(float(score), 1)})})
            LB.save(HOME, known)
        shown = ("roll", "silent", "fit", "heard") if heard else ("roll", "silent", "tags", "peak_db")
        return {"kept": kept, "rolls": [{k: x[k] for k in shown if k in x} for x in rolls], "picked_by": GE.DEFAULT_MODEL if heard else "rules, by what was measured", **({"fallback": why} if why else {}), "slot_holds_again": own,
                "next": f"load_sounds({{\"{place}\": \"{kept[0]['sound']}\"}}) and soundcheck([\"{place}\"]) tell what it is really like, or soundcheck(sounds=[...]) without loading it for good; remove_sound takes one out again" if kept else "every roll was silent"}
    return _run_or_job("sound_search", "search-" + place.replace(" ", "-"), 15.0 + iterations * (seconds + 7.0) + (15.0 if listening else 0.0), wait, work)


@mcp.tool(annotations=RO)
def compile_arrangement(arrangement: Arrangement) -> dict[str, Any]:
    """Compile a node-based arrangement (see get_guide("arrangement")) into one score per part: sections with bar counts, parts with a clip per section (score, drum pattern, chord list, reuse of another section, or rest), automation nodes, and edges or an order. Returns the timeline, each part's length, problems and warnings, and under together which parts get in each other's way, by the soundchecks of their sounds; play_arrangement_part takes the same document and plays one part."""
    cfg = _cfg()
    out = AR.compile_arrangement(arrangement, read_drums=_parse_drums)
    parts, heard = {}, {}
    for name, cp in out["parts"].items():
        ready = _ready_part(cfg, cp, auto_transpose=True)
        place = f"synth {ready['sound'][1]}" if ready["sound"] and ready["sound"][0] == "synth" else ""
        card = _checked(place) if place else None
        if card and not _turned(place):
            heard[name] = (_played(ready["score"]), card["check"])
        parts[name] = {"sound": cp.sound, "track": cp.track, "notes": len(cp.score.notes), "automations": len(cp.score.cc), "sections_with_clips": cp.clips_used,
                       "warnings": ready["warnings"], "problems": ready["problems"]}
    together: dict[str, list[str]] = {}         # what two parts do to each other: in which sections
    for section in out["sections"]:
        sounding = {name: ([n for n in notes if section.start_beat <= n[0] < section.start_beat + section.beats], check) for name, (notes, check) in heard.items()}
        for clash in SC.collide(sounding):
            together.setdefault(clash, []).append(section.name)
    return {"order": out["order"], "total_bars": out["total_bars"], "seconds": out["seconds"], "timeline": out["timeline"], "parts": parts,
            **({"together": {clash: "in " + ", ".join(dict.fromkeys(where)) for clash, where in together.items()}} if together else {})}


def _compiled_part(arrangement: dict[str, Any], part: str) -> AR.CompiledPart:
    parts = AR.compile_arrangement(arrangement, read_drums=_parse_drums)["parts"]
    if part not in parts:
        raise ValueError(f"no part {part!r}; parts: {list(parts)}")
    return parts[part]


def _ready_part(cfg: Config, cp: AR.CompiledPart, auto_transpose: bool) -> dict[str, Any]:
    """One part of an arrangement made ready to play: the sound it is for and whether to load it, its score in the range of that
    sound, and what to tell the caller."""
    sound = (cp.sound["kind"], cp.sound.get("slot")) if cp.sound else None
    load, barred = _loading(cfg, *sound) if sound else (False, [])
    score, no_clock = _fit_clock(cp.score, cfg)
    score, moved = _into_range(score, cp.sound, auto_transpose)
    return {"sound": sound, "load": load, "score": score,
            "warnings": cp.warnings + no_clock + moved + ([_NOT_LOADED] if sound and not load and not barred else []) + (_fit(score, sound) if sound else []),
            "problems": barred + validate(score, cfg, percussion=_percussion(cp.sound.get("kind"), load, cp.drums_only))}


@mcp.tool(annotations=OVERWRITES)
def play_arrangement_part(arrangement: Arrangement, part: str, record: bool = True, to_tape: bool = False, bar: TapeBar = 1, layer: Layer = False, auto_transpose: bool = True, name: str | None = None, wait: bool | None = None,
                          ready: Annotated[AcceptedElicitation[TapeReady] | Asked, Resolve(_tape_for_part)] = None) -> dict[str, Any]:
    """Play one part of an arrangement on its sound (selected first), moved by octaves into the range of that sound where it has to be (warnings says so); with record=true the take is kept like play's (USB capture, analysis, spectrogram). With to_tape=true it goes onto the track the arrangement gives it, the way record_to_tape puts a part on the tape; the song begins at `bar`, the same for every part. Parts longer than about 25 s run as a background job (poll job_status for the same result)."""
    cfg = _cfg()
    cp = _compiled_part(arrangement, part)
    fit = _ready_part(cfg, cp, auto_transpose)
    score, about = fit["score"], {"warnings": fit["warnings"]}
    if fit["problems"]:
        return {"played": False, "problems": fit["problems"], **about}
    reel, track, stop = _before_tape(cfg, ready, score.seconds(), score.tempo, cp.track, bar) if to_tape else (None, None, None)
    if stop:
        return {"played": False, **stop, **about}

    def work(job):
        kept, res = _perform(cfg, job, score, name or f"arr-{part}", record=record, reel=reel, track=track, bar=bar, layer=layer,
                             sound=fit["sound"], load=fit["load"], extra={"part": part})
        out = {"played": True, "part": part, "to_tape": to_tape, **about, **kept}
        if record:
            out["analysis"] = {k: v for k, v in res.analysis.items() if k != "notes"}
        return out
    return _run_or_job("play_arrangement_part", name or f"arr-{part}", _expected(score, tape=to_tape), wait, work)


# ------------------------------------------------------------------ effects

def _effect_of(kind: str, slot: int | None) -> str | None:
    """The effect the sound in a slot was saved with."""
    card, _ = LB.card_in(LB.load(HOME), f"{kind} {slot}")
    return card["file"]["fx"]["type"] if card else None


def _turn_effect(cfg: Config, cc_names: list[str], fx_type: str | None, knobs: dict[str, float], place: tuple[str, int] | None = None) -> dict[str, Any]:
    """Send an effect's knobs by name, or by position when the type is unknown, on the patch or the master bus; what was set. The
    messages turn the sound that is on, so one in another place is loaded first."""
    values = FX.knob_values(fx_type, knobs)
    with _device(cfg) as f:
        if place:
            _load(f, *place)
        for i, v in values.items():
            f.cc(cc_names[i], v)
    out: dict[str, Any] = {"set": {FX.labels(fx_type)[i]: v for i, v in values.items()}}
    if fx_type == "fazer" and 2 in values:
        out["rate_hz"] = FX.fazer_rate_hz(values[2])
    return out


@mcp.tool(annotations=SETS)
def set_effect(knobs: dict[str, float], fx_type: FxType | None = None, kind: OnKind = None, slot: Slot | None = None) -> dict[str, Any]:
    """Turn the effect of a sound by knob name, values 0-127: e.g. {"feedback": 90, "mix": 64} on a delay, {"bits": 30, "rate": 40} on terminal, {"lows": 40, "highs": 100} for the nitro's two frequencies. On the fazer, "rate_hz" takes the speed as a sweep rate in Hz (0.15 to 69) instead of a CC value. With kind and slot that sound is loaded first, without them it is the loaded one. Which effect it has is known from the last soundcheck; give fx_type when the human has chosen another since. Knob positions "1"-"4" always work. Values stay on the sound until revert_sound. Another effect, or this one on or off, takes author_synth_preset; get_guide("effects") says what each does."""
    cfg = _cfg(); cfg.check("sound_design")
    if (kind is None) != (slot is None):
        raise ValueError("kind and slot go together: give both to turn the effect of that sound, or neither for the loaded one")
    if slot is not None:
        cfg.check_slot(kind, slot)
    st = read_state()
    on = (kind, slot) if slot is not None else (st.get("mode"), st.get(f"{st.get('mode')}_slot"))
    t = fx_type or _effect_of(*on)
    return {"effect": t, **_turn_effect(cfg, FX.PATCH_KNOBS, t, knobs, (kind, slot) if slot is not None else None),
            "note": "live edit on the loaded sound; it stays until revert_sound"}


@mcp.tool(annotations=SETS)
def set_master_effect(knobs: dict[str, float], fx_type: FxType | None = None,
                      choice: Annotated[AcceptedElicitation[MasterEffectChoice] | Asked, Resolve(_ask_master_effect)] = None) -> dict[str, Any]:
    """Turn the master bus effect by knob name, values 0-127, as in set_effect. The master effect type is chosen by hand in the mixer and no MIDI message reports it: pass fx_type, record it once with set_device_state(master_fx=...), or, in a client that shows forms, let this tool ask the human which effect the mixer's T3 page shows when the type is unknown (the answer is remembered). Heard on the main mix alone, and not recorded to tape."""
    cfg = _cfg(); cfg.check("master")
    t = fx_type or read_state().get("master_fx")
    answer = _answer(choice)
    if not t and isinstance(answer, MasterEffectChoice):
        t = answer.fx_type
        update_state(master_fx=t, source="human")
    if not t and not FX.by_position(knobs):
        raise ValueError("the master effect type is unknown; ask the human which effect the mixer's T3 page shows, then set_device_state(master_fx=that) or pass fx_type, or give the knobs by position, \"1\" to \"4\"")
    return {"master_effect": t, **_turn_effect(cfg, FX.MASTER_KNOBS, t, knobs)}


# ------------------------------------------------------------------ resources and prompts

@mcp.resource("opbridge://guide/{topic}")
def guide_resource(topic: str) -> str:
    """The same reference text as get_guide, as a resource; the long ones come whole."""
    return knowledge.guide(topic)


@mcp.resource("opbridge://takes/{id}.json", mime_type="application/json")
def take_record_resource(id: str) -> str:
    """The saved record of a take, audition or seed in the current session: score, analysis and paths (what get_take returns)."""
    j = _take_json(_cfg(), id)
    if not j:
        raise ResourceError(f"no record for {id!r} in the current session; list_takes and list_seeds show the ids")
    return json.dumps(j, indent=1)


@mcp.resource("opbridge://takes/{id}.png", mime_type="image/png")
def take_spectrogram_resource(id: str) -> bytes:
    """The spectrogram drawn when the take, audition or seed was saved (the image view_spectrogram shows)."""
    try:
        with open(_take_png(_cfg(), id), "rb") as f:
            return f.read()
    except FileNotFoundError as e:
        raise ResourceError(str(e)) from e


@mcp.resource("opbridge://takes/{id}.wav", mime_type="audio/wav")
def take_audio_resource(id: str) -> bytes:
    """The recorded audio of a take, audition or seed, the file as saved, up to 100 MB, which is almost five minutes (hear_take cuts an excerpt as an audio block)."""
    try:
        with open(_take_wav(_cfg(), id), "rb") as f:
            if (size := os.fstat(f.fileno()).st_size) > 100_000_000:         # it goes out as one line of text, and nothing else is answered meanwhile
                raise ResourceError(f"{id} has {size // 1_000_000} MB, too much for one answer: hear_take(\"{id}\") cuts out a part")
            return f.read()
    except FileNotFoundError as e:
        raise ResourceError(str(e)) from e


@mcp.prompt()
def make_a_track(brief: str = "a short piece") -> str:
    """Starting prompt for composing on the Field through this bridge."""
    return f"Make {brief} on the OP-1 field using the op-bridge tools. Read get_guide('quickstart') first and go by it. Use a seed if one exists."


def run(transport: str = "stdio", host: str = "127.0.0.1", port: int = 8765, path_secret: str | None = None, public: bool = False,
        confine: bool | None = None, public_url: str | None = None, allow_origins: tuple[str, ...] | list[str] = (), oauth: bool = False,
        oauth_redirects: tuple[str, ...] | list[str] = ()) -> None:
    """Serve. `confine` limits the tools that take a file path to OP_BRIDGE_HOME; None means on over HTTP, where whoever
    has the URL is a client (a tunnel, a forwarded port, another program on this computer), and off over stdio, where the
    only client is the program that started the server. `public_url` is the address a tunnel gives the server: the Host
    and Origin checks stay on and let through that address, this computer's own, and the Origins in `allow_origins`.
    `oauth` makes every client sign in at that address (signin.py), where a sign-in may also be sent back to `oauth_redirects`."""
    global CONFINED
    CONFINED = transport != "stdio" if confine is None else bool(confine)
    try:
        _serve(transport, host, port, path_secret, public, public_url, allow_origins, oauth, oauth_redirects)
    finally:
        _leave()


def end_well(stdio: bool) -> None:
    """For a process that is nothing but this server: see to it that it lets go of the Field also when a signal ends it, and, over
    stdio, that it does end when its client is gone."""
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) is not signal.SIG_IGN:         # as nohup leaves it, to outlive its terminal
            signal.signal(getattr(signal, name), _ended)
    if stdio:
        with contextlib.suppress(OSError):          # a copy of its end of the line, because the SDK puts something else in the place of 0
            threading.Thread(target=_end_with_the_client, args=(os.dup(0),), name="op-bridge-client", daemon=True).start()


def _leave() -> None:
    """What comes before the end of the server, however it ends: everything that runs is stopped, so that no note hangs, no tape
    runs on and the Field does not stay on its connect screen. A client that has closed the connection kills its server after a
    few seconds, so what does not come to its own end by then is cut short."""
    global _leave_by
    JOBS.stop(over=True)
    _leave_by = _leave_by or time.monotonic() + LAST
    while _device_lock.locked() and time.monotonic() < _leave_by:
        time.sleep(0.02)
    if f := _playing:
        def let_go():
            with contextlib.suppress(Exception):
                f.let_go()
        last = threading.Thread(target=let_go, daemon=True)         # what holds it up may hold the port too
        last.start(); last.join(0.5)


_leave_by: float | None = None
LAST = 3.0                      # seconds that what still runs gets to come to its own end
GRACE = 6.0                     # seconds a server may outlive its client: what stops at all has stopped by then


def _ended(number: int, _frame: Any) -> None:
    """The server is told to end by a signal, which would otherwise end it at once, in the middle of a note."""
    _leave()
    signal.signal(number, signal.SIG_DFL)
    os.kill(os.getpid(), number)


def _end_with_the_client(line: int) -> None:
    """End a server whose client is gone, even when something in it hangs that nothing can stop. It would live on, unseen, and hold
    the Field, and every other server would find it busy."""
    try:
        client = select.poll()
        client.register(line, select.POLLHUP)       # macOS says that the other end is closed only to who asks for it, and wakes nobody up for it
        while not any(what & select.POLLHUP for _, what in client.poll(0)):
            time.sleep(1.0)
    except (AttributeError, OSError, ValueError):       # no such thing here, or no client to look after
        return
    time.sleep(GRACE)
    _leave()
    os._exit(1)


LOCAL_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*", "127.0.0.1", "localhost", "[::1]"]         # the Host and Origin of a client on this computer: as the SDK lets
LOCAL_ORIGINS = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*",                      # them through by itself for a server only it reaches, and without
                 "http://127.0.0.1", "http://localhost", "http://[::1]"]                            # a port too, as a header names port 80
KNOWN_ORIGINS = ["https://claude.ai", "https://claude.com", "https://chatgpt.com"]  # the web clients the setup names, should their requests say where they are from
_turned_away = logging.getLogger("op_bridge.refused")


def public_address(url: str) -> str:
    """An address as a Host or Origin header names it, scheme://host with the port only when it is not the scheme's own, in
    lower case and in the letters a header has (xn-- for a name in other letters): of --public-url, the address a tunnel gives
    the server, or of an --allow-origin. A ValueError says what is wrong."""
    wrong = ValueError(f"{url!r} is not an address like https://field.example.com: the scheme, the host and at most a port, without a path")
    try:
        u = urlsplit(url.strip() if "://" in url else "https://" + url.strip())
        port, name = u.port, u.hostname or ""
        host = f"[{ipaddress.IPv6Address(name)}]" if ":" in name else name.removesuffix(".").encode("idna").decode("ascii")
    except ValueError as e:              # a port that is none, an address in brackets that is none, a name that no header can hold
        raise wrong from e
    if u.scheme not in ("http", "https") or not re.fullmatch(r"\[[0-9a-f:.]+\]|(?!null$)[a-z0-9]([a-z0-9.-]*[a-z0-9])?", host) or port == 0 \
            or u.username or u.password or u.path.strip("/") or u.query or u.fragment:
        raise wrong
    return f"{u.scheme}://{host}" + (f":{port}" if port and port != {"http": 80, "https": 443}[u.scheme] else "")


def checks_for(public_url: str, allow_origins: tuple[str, ...] | list[str] = ()) -> Any:
    """The SDK's Host and Origin checks for a server behind a tunnel: a request must be for the tunnel's host or this computer's
    own, and one that names an Origin must come from the tunnel's address, a known web client, one of `allow_origins` or this
    computer. A request without an Origin, which is what a client that is no web page sends, passes on its Host alone."""
    from mcp.server.transport_security import TransportSecuritySettings
    address = public_address(public_url)
    scheme, _, host = address.partition("://")
    hosts = [host] if host.rpartition(":")[2].isdigit() else [host, f"{host}:{443 if scheme == 'https' else 80}"]
    origins = dict.fromkeys([address, *KNOWN_ORIGINS, *(public_address(o) for o in allow_origins), *LOCAL_ORIGINS])
    return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts + LOCAL_HOSTS, allowed_origins=list(origins))


def _listed(value: str, allowed: list[str]) -> bool:
    """Whether the SDK finds a Host or an Origin in its list: as it stands there, or with any port where the entry ends in :*."""
    return value in allowed or any(a.endswith(":*") and value.startswith(a[:-1]) for a in allowed)


def _naming_refusals(app: Any, sec: Any) -> Any:
    """The app, which also says whom the SDK's checks have refused, and how to let them in: the SDK logs the header it found
    invalid, and whoever runs the server must also know what to start it with. The flag is named only for an Origin that
    --allow-origin takes as it stands, so that nothing a stranger sent is in a command to copy. The path, which holds the
    secret, is not logged."""
    from starlette.datastructures import Headers

    async def named(scope: dict[str, Any], receive: Any, send: Any) -> None:
        async def watched(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start" and message["status"] in (403, 421):
                said = Headers(scope=scope)             # the first of each name, which is the one the SDK checks
                host, origin = said.get("host", ""), said.get("origin")
                if message["status"] == 421 and not _listed(host, sec.allowed_hosts):
                    _turned_away.warning("Refused a request for Host %r: --public-url names %s. Start the server with the address the tunnel shows.", host[:200], sec.allowed_hosts[0])
                elif message["status"] == 403 and origin and not _listed(origin, sec.allowed_origins):
                    _turned_away.warning("Refused a request from Origin %r.%s", origin[:200],
                                         f" If that is a client of yours, start the server again with --allow-origin {origin}" if _allowable(origin) else "")
            await send(message)
        await app(scope, receive, watched if scope["type"] == "http" else send)
    return named


def _allowable(origin: str) -> bool:
    """Whether --allow-origin, given this Origin as the header has it, would let it through."""
    try:
        return public_address(origin) == origin
    except ValueError:
        return False


def _serve(transport: str, host: str, port: int, path_secret: str | None, public: bool, public_url: str | None = None,
           allow_origins: tuple[str, ...] | list[str] = (), oauth: bool = False, oauth_redirects: tuple[str, ...] | list[str] = ()) -> None:
    if transport == "stdio":
        _server.run(transport="stdio")
        return
    from mcp.server.transport_security import TransportSecuritySettings
    path = f"/{path_secret}/mcp" if path_secret else "/mcp"
    # Behind a tunnel the Host header is the tunnel's. With public_url the SDK's checks stay on and know that host; with public
    # alone, the fallback, the DNS-rebinding check is off and any Host and Origin pass. Locally, None lets the SDK allow the
    # loopback hosts; settings with the check on and no allowed_hosts would refuse every request with 421.
    if public and public_url is not None:
        raise ValueError("public turns the Host and Origin checks off and public_url keeps them on: give one of them")
    sec = TransportSecuritySettings(enable_dns_rebinding_protection=False) if public else checks_for(public_url, allow_origins) if public_url is not None else None
    import uvicorn
    if oauth:
        if not public_url or path_secret:
            raise ValueError("sign-in needs the public address clients reach the server at, and takes the place of a secret in the URL")
        from .signin import SignIn
        app = _signin_app(SignIn(public_url, redirects=tuple(oauth_redirects)), host, sec)
    else:
        app = _server.streamable_http_app(host=host, streamable_http_path=path, transport_security=sec)
    if public_url is not None:
        app = _naming_refusals(app, sec)
    # as the SDK serves it, except that a call that is still at work when the server is told to end gets one second, and not all it wants
    # and that uvicorn logs no line for each request when the URL holds the secret (the secret is the only key, and a log is read by
    # others) or when clients sign in (those lines would carry the query; signin.RequestLog writes lines without it)
    uvicorn.run(app, host=host, port=port, log_level=_server.settings.log_level.lower(), timeout_graceful_shutdown=1, access_log=not (path_secret or oauth))


def _signin_app(door: Any, host: str, transport_security: Any = None) -> Any:
    """The HTTP app of a server whose clients sign in: the MCP endpoint answers only a request with a token this server
    issued (401 otherwise, naming where to sign in), beside the SDK's OAuth routes and the page that asks for the code.
    The server object was made without auth when this module was loaded, so the app is built one level down, where the
    SDK's own streamable_http_app hands the same arguments."""
    from .signin import RequestLog
    app = _server._lowlevel_server.streamable_http_app(
        streamable_http_path=door.mcp_path, transport_security=transport_security, host=host, auth=door.settings, token_verifier=door.verifier(),
        auth_server_provider=door, custom_starlette_routes=door.routes(), debug=_server.settings.debug)
    app.router.routes.insert(0, door.metadata_route())
    app.add_middleware(RequestLog, say=door.say)
    return app
