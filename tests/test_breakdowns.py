"""What the bridge does when something breaks in the middle: the cable comes out, the Field's files or another program do not answer,
another server holds what is needed. Every call comes back soon and says what to do, and the next one works."""
import contextlib
import os
import signal
import struct
import subprocess
import sys
import threading
import time

import anyio
import numpy as np
import pytest
import soundfile as sf
from mcp import Client as InProcess
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import library as LB, mtp, presets as P, server as srv, session, speech as SP
from op_bridge.jobs import Cancelled
from tests.test_guided_mode import PLAYED, REFUSED, _wav
from tests.test_server_end import _hanging
from tests.virtual_field import VirtualField, connect, preset, shelve

LINE = {"tempo": 100, "send_clock": False, "tail_seconds": 0.3, "notes": [{"start": n, "duration": 1, "pitch": "C3"} for n in range(8)]}


# --------------------------------------------------------------------------- another server, or another call, holds the files

HOLDS = "import fcntl, sys, time; f = open(sys.argv[1] + '/.lock', 'w'); fcntl.flock(f, fcntl.LOCK_EX); print('held', flush=True); time.sleep(60)"


@pytest.fixture
def home(tmp_path, monkeypatch):
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(tmp_path))
    return str(tmp_path)


@pytest.fixture
def held_elsewhere(home):
    shelve(home, preset("dimension", "glass"))
    other = subprocess.Popen([sys.executable, "-c", HOLDS, home], stdout=subprocess.PIPE, text=True)
    assert other.stdout.readline() == "held\n"
    yield home
    other.kill(); other.wait()


def test_files_that_somebody_else_holds_are_waited_for_only_so_long(held_elsewhere, monkeypatch):
    monkeypatch.setattr(session.OWN_FILES, "wait", 0.5)
    begin = time.monotonic()
    with pytest.raises(TimeoutError, match="another op-bridge"):
        session.update_state(tempo_bpm=90.0)
    assert time.monotonic() - begin < 2.0 and not os.path.exists(session.state_path()), "nothing was written past the other one"
    with pytest.raises(ToolError, match="another op-bridge"):
        srv.describe_sound("synth 3", "warm")


def test_a_thread_of_the_same_server_is_waited_for_only_so_long(home, monkeypatch):
    monkeypatch.setattr(session.OWN_FILES, "wait", 0.3)
    go, done = threading.Event(), threading.Event()

    def visit():
        with session.OWN_FILES:
            go.set(); done.wait(10)
    threading.Thread(target=visit, daemon=True).start()
    go.wait(5)
    try:
        with pytest.raises(TimeoutError, match="another op-bridge"):
            session.update_state(tempo_bpm=90.0)
    finally:
        done.set()


def test_what_is_known_is_told_while_somebody_else_writes(held_elsewhere):
    """A visit to the Field's files holds them for seconds. Whoever only wants to read does not wait for that."""
    begin = time.monotonic()
    assert srv.sounds(find="glass")["found"]["synth"]["glass"] and srv.get_status()["sounds"]["in_library"]["synth"] == 1
    assert time.monotonic() - begin < 2.0


# --------------------------------------------------------------------------- the Field's files answer strangely, or not at all

class Pipe:
    """The Field's end of the cable, which says what a test has written down for it, and then nothing."""
    packet = 512

    def __init__(self, *says):
        self.says, self.closed, self.cancelled, self.asked = list(says), 0, 0, []

    def write(self, data, ms=0):
        self.asked.append(struct.unpack("<HH", data[4:8])[1])

    def read(self, ms=0):
        if not self.says:
            raise mtp.Stalled("the Field stopped answering (e0004051)")
        return self.says.pop(0)

    def cancel(self, transaction):
        self.cancelled += 1
        return True

    def close(self):
        self.closed += 1


def answer(transaction, data=None, code=mtp.OK):
    return (struct.pack("<IHHI", 12 + len(data), 2, 0, transaction) + data if data is not None else b"") + struct.pack("<IHHI", 12, 3, code, transaction)


def within(seconds, call):
    """What a call returns or raises, if it does so in time: a loop without an end is no reason for the tests to have none."""
    out = []

    def run():
        try:
            out.append(call())
        except BaseException as e:
            out.append(e)
    t = threading.Thread(target=run, daemon=True); t.start(); t.join(seconds)
    assert out, f"it did not come back within {seconds} s"
    return out[0]


SILENCE = b"\0" * 4096          # what a kit has between its hits: the rest of a file that was cut off
OPENED = answer(0), answer(1, struct.pack("<II", 1, 0x10001))


def test_the_rest_of_a_visit_that_was_cut_off_does_not_hold_the_next_one_up():
    pipe = Pipe(SILENCE)
    e = within(2.0, lambda: mtp.FieldFiles(pipe))
    assert isinstance(e, mtp.FileModeError) and pipe.closed, "read as an answer, silence has no length, and the reader went round and round"
    pipe = Pipe(SILENCE, *OPENED)
    files = within(2.0, lambda: mtp.FieldFiles(pipe))
    assert isinstance(files, mtp.FieldFiles) and pipe.cancelled == 1, "what was left is cleared away, and then it opens"
    pipe.says = [SILENCE]
    within(2.0, files.close)
    assert pipe.closed


def test_a_strange_answer_at_the_door_leaves_nothing_open():
    pipe = Pipe(answer(0), answer(1, b"\1\0\0\0"), answer(2))
    assert isinstance(within(2.0, lambda: mtp.FieldFiles(pipe)), mtp.FileModeError)
    assert pipe.closed and pipe.asked[-1] == mtp.CLOSE, "or the Field stays on its connect screen, and the next visit finds the cable taken"


def test_a_visit_moves_no_more_than_it_may(home, monkeypatch):
    """The Field's software ran out of memory once. What is read from the slots and from the human's own folders counts together."""
    kits = {f"drum {n}": preset("drum", f"kit {n}", start=[n] * 24) for n in range(1, 9)}
    own = {f"drum/user/mine {n}.aif": P.preset_bytes(preset("drum", f"mine {n}", end=[n] * 24)) for n in range(1, 9)}
    field = connect(monkeypatch, srv, VirtualField(slots=kits, own=own))
    monkeypatch.setattr(LB, "VISIT", 1_500_000)
    srv.soundcheck(["drum"], play=False, wait=True)
    assert max(field.traffic) < 1_500_000 + 500_000, field.traffic
    for _ in range(9):
        srv.soundcheck(["drum 1"], play=False, wait=True)
    assert max(field.traffic) < 1_500_000 + 500_000 and len(srv.sounds()["library"]["drum"]) == 16, "the rest comes with the next visits"


# --------------------------------------------------------------------------- the cable comes out

class Endless(BaseException):
    """What a loop without an end is stopped with: no tool takes it for an error of its own."""


@pytest.fixture
def no_loop_without_an_end():
    def stop(*_):
        raise Endless
    before = signal.signal(signal.SIGALRM, stop)
    yield lambda: signal.alarm(20)
    signal.alarm(0); signal.signal(signal.SIGALRM, before)


CALLS = {**{tool: args for tool, args in {**REFUSED, **PLAYED}.items() if tool not in ("remove_sound",)}, "capture_seed": {"wait_seconds": 5, "max_seconds": 5}, "get_status": {},
         "soundcheck of a kit": {"slots": ["drum 2"], "hear": False}, "soundcheck of the library": {"sounds": ["x"], "hear": False}, "a take on the tape": {"score": LINE}}
OF = {"soundcheck of a kit": "soundcheck", "soundcheck of the library": "soundcheck", "a take on the tape": "record_to_tape"}


@pytest.mark.parametrize("what", sorted(CALLS))
def test_a_cable_that_comes_out_ends_every_call_soon_and_the_next_one_works(what, tmp_path, monkeypatch, no_loop_without_an_end):
    def ready(n):
        home = tmp_path / str(n); home.mkdir()
        for module in (session, srv):
            monkeypatch.setattr(module, "HOME", str(home))
        monkeypatch.setattr(srv, "_left_files_at", 0.0)         # by the clock of another software Field
        shelve(str(home), preset("dimension", "x"), preset("cluster", "swarm"))
        slots = {"synth 1": preset("fm", "low end"), "synth 8": preset("pulse", "blips"), "drum 1": preset("drum", "cherry"), "drum 2": preset("drum", "vinyl", start=[7] * 24)}
        field = connect(monkeypatch, srv, VirtualField(slots=slots, firmware="1.7.6", clock_bpm=100.0))
        args = {k: _wav(str(home)) if k == "wav_path" else v for k, v in CALLS[what].items()}
        call = getattr(srv, OF.get(what, what))
        if "wait" in call.__wrapped__.__code__.co_varnames:
            args["wait"] = True
        return field, lambda: call(**args)

    def seconds(field, call):
        begin = field.timer.now
        no_loop_without_an_end()
        try:
            worked, said = True, call()
        except ToolError as e:
            worked, said = False, str(e)
        signal.alarm(0)
        return field.timer.now - begin, worked, said
    field, call = ready("whole")
    counted = [0]
    monkeypatch.setattr(field, "unplugged", lambda asks=1: counted.__setitem__(0, counted[0] + asks) or False)
    usual, worked, said = seconds(field, call)
    assert worked, said
    for after in sorted({0, 1, counted[0] // 3, counted[0] // 2, counted[0] - 1}):
        field, call = ready(after)
        field.pull_after = after
        took, _, said = seconds(field, call)
        where = f"{what}: pulled after {after} of {counted[0]}, it took {took:.0f} s of {usual:.0f}: {str(said)[:300]}"
        assert took < usual + 15, where
        assert not srv._device_lock.locked() and session.OWN_FILES._depth == 0, where
        field.plug_in(); field.in_file_mode = False
        assert srv.select_sound("synth", 1)["loaded"] == "synth 1", where
        assert _hanging([str(m) for _, m in field.log]) == ([], what == "tape" and after > 0), where        # that tool sets it going to run on


@pytest.mark.parametrize("after", [4, 8, 12])
def test_nothing_is_kept_of_a_recording_the_field_has_left(home, monkeypatch, after):
    """What was not heard would be taken for silence and stay with the sound. And macOS goes on recording with the Mac's own microphone."""
    field = connect(monkeypatch, srv, VirtualField(slots={"synth 1": preset("fm", "low end"), "drum 1": preset("drum", "cherry")}))
    srv.soundcheck(["synth 1", "drum 1"], play=False, wait=True)
    for place in ("synth 1", "drum 1"):
        field.plug_in(); field.pull_after = after
        monkeypatch.setattr(srv, "_read_slots", lambda *a, **k: LB.load(home))          # the visit is not what this is about
        with contextlib.suppress(ToolError):
            assert "the Field is gone" in srv.soundcheck([place], hear=False, wait=True)["checked"][place]["error"]
        assert field.unplugged(0) and not srv.sounds(place).get("check") and not srv.KT.saved_maps(home), place
    field.plug_in(); srv.select_sound("synth", 1); field.pull_after = 1
    with pytest.raises(ToolError, match="the Field is gone"):
        srv.audition(["C4"], seconds=1.0)
    assert srv.list_takes() == {"takes": [], "total": 0}


def test_a_field_that_usb_does_not_tell_of_is_played_all_the_same(home, monkeypatch):
    """Its USB number was seen in one setting only, and other computers do not tell at all."""
    field = connect(monkeypatch, srv, VirtualField(slots={"synth 1": preset("fm", "low end")}))
    monkeypatch.setattr(mtp, "mode", lambda: None)
    assert srv.play(LINE)["analysis"]["notes_heard"] == 8 and srv.keep_sound("synth 1", "x")["kept"] and field.sent("note_off")


# --------------------------------------------------------------------------- other programs, and the Mac itself

def _program(folder, name, body):
    path = folder / name
    path.write_text("#!/bin/sh\n" + body); path.chmod(0o755)


def test_speech_that_never_ends_is_asked_for_once_more(tmp_path, monkeypatch):
    """macOS's say does that when the Mac's list of audio devices changes meanwhile."""
    sf.write(tmp_path / "said.wav", np.zeros(4410), SP.RATE, subtype="PCM_16")
    _program(tmp_path, "say", f'[ -e "{tmp_path}/once" ] || {{ touch "{tmp_path}/once"; exec sleep 100; }}\ncp "{tmp_path}/said.wav" "$2"\n')
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setattr(SP, "PATIENCE", 0.5)
    begin = time.monotonic()
    assert len(SP.speak("words that nobody has said yet")) == 4410 and time.monotonic() - begin < 5.0
    _program(tmp_path, "say", "exec sleep 100\n")
    with pytest.raises(RuntimeError, match="did not come to an end, twice"):
        SP.speak("and others")


@pytest.mark.skipif(sys.platform != "darwin", reason="the way of macOS")
def test_a_port_that_comes_after_the_first_call_is_seen_by_every_thread():
    """Every call of a tool runs on another thread, and the Field may be switched on long after the first."""
    code = """if 1:
        import subprocess, sys, threading, time
        from op_bridge import device as D
        t = threading.Thread(target=D.midi_output_names); t.start(); t.join()
        port = subprocess.Popen([sys.executable, "-c", "import rtmidi, sys; m = rtmidi.MidiIn(); m.open_virtual_port('late'); print('open', flush=True); sys.stdin.read()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        port.stdout.readline()
        def until(there):
            end = time.time() + 3
            while time.time() < end and any("late" in n for n in D.midi_output_names()) != there: time.sleep(0.05)
            print(time.time() < end, flush=True)
        for there in (True, False):
            t = threading.Thread(target=until, args=(there,)); t.start(); t.join()
            port.stdin.close()
    """
    env = {k: v for k, v in os.environ.items() if k != "MIDO_BACKEND"}
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, env=env).stdout.split() == ["True", "True"]


@pytest.mark.anyio
async def test_stop_is_heard_while_a_model_listens(home, monkeypatch):
    """The model is asked on threads of its own, which are not told that the call they work for is over."""
    connect(monkeypatch, srv, VirtualField(slots={"synth 3": preset("fm", "low end")}))
    begun, over = threading.Event(), threading.Event()

    def listens(*a, cancel=None, **k):
        begun.set()
        while not cancel.is_set():
            time.sleep(0.02)
        over.set()
        raise Cancelled()
    monkeypatch.setattr(srv.LI, "listen", listens)
    monkeypatch.setattr(srv.GE, "status", lambda home: {"configured": True})
    async with InProcess(srv._server) as c:
        with anyio.move_on_after(20) as scope:
            async with anyio.create_task_group() as calls:
                calls.start_soon(c.call_tool, "soundcheck", {"slots": ["synth 3"], "wait": True})
                assert await anyio.to_thread.run_sync(begun.wait, 15)
                calls.cancel_scope.cancel()
        assert not scope.cancelled_caught and await anyio.to_thread.run_sync(over.wait, 3)


def test_a_slot_that_was_borrowed_when_the_server_was_killed_says_so(home, monkeypatch):
    shelve(home, preset("dimension", "glass"))
    field = connect(monkeypatch, srv, VirtualField(slots={"synth 8": preset("pulse", "blips")}))
    monkeypatch.setattr(srv, "_give_back", lambda *a: None)             # it does not come to it
    srv.soundcheck(sounds=["glass"], hear=False, wait=True)
    assert field.slots["synth 8"].name == "glass"
    assert 'load_sounds({"synth 8": "blips"}) puts its own sound back' in srv.sounds()["slots"]["synth 8"]["borrowed"]
    srv.load_sounds({"synth 8": "blips"}, wait=True)
    monkeypatch.setattr(srv, "_read_slots", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("the server was killed")))
    with pytest.raises(ToolError, match="killed"):
        srv.soundcheck(sounds=["glass"], again=True, hear=False, wait=True)
    assert field.slots["synth 8"].name == "glass" and session.read_state()["owed"] == {"synth 8": "blips"}, "it is noted before the slot gets anything"


@pytest.mark.parametrize("tool", ["soundcheck", "sound_search"])
def test_a_slot_that_is_borrowed_once_more_gets_back_what_it_had_at_first(home, monkeypatch, tool):
    """After a server was killed, the slot still holds what was lent to it, and somebody tries again."""
    shelve(home, preset("dimension", "glass"), preset("pulse", "blips"))
    field = connect(monkeypatch, srv, VirtualField(slots={"synth 8": preset("dimension", "glass")}))
    session.update_state(owed={"synth 8": "blips"})
    if tool == "soundcheck":
        srv.soundcheck(sounds=["glass"], hear=False, wait=True)
    else:
        srv.sound_search("synth 8", "a bass", "dusk", iterations=2, hear=False, wait=True)
    assert field.slots["synth 8"].name == "blips" and not session.read_state()["owed"]


def test_a_slot_that_has_its_own_sound_back_is_owed_nothing(home, monkeypatch):
    shelve(home, preset("dimension", "glass"))
    field = connect(monkeypatch, srv, VirtualField(slots={"synth 8": preset("pulse", "blips")}))
    srv.soundcheck(sounds=["glass"], hear=False, wait=True)
    assert field.slots["synth 8"].name == "blips" and "borrowed" not in srv.sounds()["slots"]["synth 8"]


def test_a_field_that_was_left_showing_its_files_is_named_and_brought_back(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField(slots={"synth 3": preset("fm", "low end")}))
    field.in_file_mode = True
    of_the_test = srv._field
    monkeypatch.setattr(srv, "_field", _field_of_the_server)
    with pytest.raises(ToolError, match=r"showing its files.*soundcheck\(play=false\) takes it out"):
        srv.select_sound("synth", 1)
    assert "showing its files" in srv.get_status()["field"]["hint"]
    monkeypatch.setattr(srv, "_field", of_the_test)
    assert srv.soundcheck(["synth 3"], play=False, wait=True)["slots"]["synth 3"]["sound"] == "low end" and srv.select_sound("synth", 1)["loaded"]


_field_of_the_server = srv._field


def test_answers_have_a_size_and_takes_a_length(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    folder = os.path.join(session.session_dir("default"), "takes"); os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "long.wav"), "wb") as f:
        f.truncate(130_000_000)
    with pytest.raises(Exception, match="too much for one answer.*hear_take"):
        srv.take_audio_resource("long")
    sf.write(os.path.join(home, "hours.wav"), np.zeros(700 * 100), 100)
    with pytest.raises(ToolError, match="600 s at most"):
        srv.stream_to_tape(os.path.join(home, "hours.wav"), start="now")
