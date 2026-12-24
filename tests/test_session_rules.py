"""The bridge's own files: settings that cannot be trusted stop it until they are repaired, and a damaged file is set
aside instead of overwritten."""
import contextlib
import glob
import json
import os
import time

import pytest

from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import cli, server as srv, session
from op_bridge.jobs import Jobs
from op_bridge.session import Config
from tests.virtual_field import VirtualField, connect


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


@pytest.mark.parametrize("damage", ['{"midi_channel": 5, "current_session": "ta', '{"midi_channel": 17}', '{"midi_channel": "5"}', '["x"]', "", '{"latency_ms": NaN}', '{"current_session": 3}'])
def test_damaged_settings_never_open_the_field(home, capsys, damage):
    """The defaults may name another MIDI channel than the Field listens on, so a settings file the bridge cannot trust stops
    it until the human repairs it."""
    path = os.path.join(home, "config.json")
    with open(path, "w") as f:
        f.write(damage)
    for look in (srv.sounds, lambda: srv.describe_sound("synth", 1, "x", is_now="x")):
        with contextlib.suppress(ToolError):            # these may answer or wait for the repair, but the file stays where it is
            look()
    for call in (lambda: srv.set_master({"drive": 1}), lambda: srv.play({"tempo": 100, "notes": []}), srv.get_status, lambda: srv.soundcheck(["synth 1"])):
        with pytest.raises(ToolError, match="settings in .* are damaged.*op-bridge channel"):
            call()
    assert cli.main(["status"]) == 2 and "are damaged" in capsys.readouterr().err and open(path).read() == damage, "nothing wrote over it"
    assert cli.main(["channel", "3"]) == 0
    assert Config.load().midi_channel == 3
    kept = glob.glob(path + ".damaged-*")
    assert len(kept) == 1 and open(kept[0]).read() == damage and kept[0] in capsys.readouterr().err


def test_a_repair_keeps_the_settings_that_can_be_read(home, capsys):
    with open(os.path.join(home, "config.json"), "w") as f:
        json.dump({"midi_channel": 0, "latency_ms": 11.5, "current_session": "tape two"}, f)
    assert cli.main(["channel", "4"]) == 0 and "midi_channel cannot be 0" in capsys.readouterr().err
    cfg = Config.load()
    assert (cfg.midi_channel, cfg.latency_ms, cfg.current_session) == (4, 11.5, "tape two")


def test_settings_from_an_older_version_still_load(home):
    """Guided mode and its limits are gone; a file that still names them is read for what is left."""
    with open(os.path.join(home, "config.json"), "w") as f:
        json.dump({"mode": "guided", "midi_channel": 5, "latency_ms": 9.0, "current_session": "old", "constraints": {"key": "D minor", "allow_master": False}}, f)
    cfg = Config.load()
    assert (cfg.midi_channel, cfg.latency_ms, cfg.current_session) == (5, 9.0, "old")
    assert srv.get_status()["session"] == "old"
    cfg.save()
    assert set(json.load(open(os.path.join(home, "config.json")))) == {"midi_channel", "latency_ms", "current_session"}


def test_a_hanging_note_can_be_silenced_with_damaged_settings(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    with open(os.path.join(home, "config.json"), "w") as file:
        file.write('{"midi_channel": 99}')
    srv.panic()
    assert [m.channel for m in f.sent("control_change") if m.control == 123] == list(range(16))
    f.log.clear()
    with pytest.raises(ToolError, match="are damaged"):
        srv.audition(["C4"], 0.2)
    assert f.log == [], "everything else waits for the repair"


def test_ids_never_repeat(home):
    ids = [session.new_id(name) for name in ["take", "Take"] * 25 + ["take/2"] * 3]
    assert len({i.lower() for i in ids}) == 53 and all(i.lower().startswith("take-") for i in ids), "two short takes in one second are two files, on a disk that ignores capitals too"


def test_a_damaged_state_file_is_kept_aside(home, capfd):
    with open(session.state_path(), "w") as f:
        f.write('{"mode": "drum", "drum_slot": 3')
    assert srv.get_status()["field_state"] == {}
    kept = glob.glob(session.state_path() + ".damaged-*")
    assert len(kept) == 1 and open(kept[0]).read().endswith('"drum_slot": 3') and "could not be read" in capfd.readouterr().err
    srv.set_device_state(mode="synth", synth_slot=2)
    assert json.load(open(session.state_path()))["synth_slot"] == 2


def test_a_job_that_fails_after_a_cancel_request_says_failed(home):
    jobs = Jobs()
    def work(job):
        job.cancel.wait(2)
        raise RuntimeError("the cable came out")
    j = jobs.start("a", "test", "a", 1.0, work)
    assert j.status == "running"
    jobs.cancel("a")
    for _ in range(100):
        if j.done:
            break
        time.sleep(0.01)
    assert j.status == "failed" and "cable" in j.snapshot()["error"]


def test_a_failed_write_leaves_the_old_file(home):
    path = os.path.join(home, "x.json")
    session.write_json(path, {"a": 1})
    class Unprintable:
        def __str__(self): raise RuntimeError("no")
    with pytest.raises(RuntimeError):
        session.write_json(path, {"a": Unprintable()})
    assert json.load(open(path)) == {"a": 1} and os.listdir(home) == ["x.json"]
