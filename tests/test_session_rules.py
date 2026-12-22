"""The human's rules and the bridge's own files: constraints from the model and from the command line pass the same checks,
a value that would leave nothing allowed is refused, and a damaged file is set aside instead of overwritten."""
import contextlib
import glob
import json
import os
import time

import pytest

from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import cli, server as srv, session
from op_bridge.jobs import Jobs
from op_bridge.session import Config, Constraints
from tests.virtual_field import VirtualField, connect


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    monkeypatch.setattr(srv, "CATALOG", str(d / "engine-catalog.json"))
    return str(d)


def test_the_model_can_only_tighten(home):
    Config(mode="guided", constraints=Constraints(tempo_range=[80, 120], allowed_slots=["synth 1", "synth 2"], max_polyphony=4, allow_master=False)).save()
    out = srv.set_constraints({"tempo_range": [100, 200], "allowed_slots": ["synth 2", "drum 1"], "max_polyphony": 8, "allow_master": True, "key": "D minor"})
    c = Config.load().constraints
    assert c.tempo_range == [100, 120] and c.allowed_slots == ["synth 2"] and c.max_polyphony == 4 and c.allow_master is False and c.key == "D minor", out
    for nothing_left in ({"tempo_range": [130, 140]}, {"allowed_slots": ["drum 8"]}, {"tempo": 90}):
        with pytest.raises(ToolError):
            srv.set_constraints(nothing_left)
    for lifted in ({"key": None}, {"allowed_slots": None}, {"key": "C major"}, {"extra_pitch_classes": [1]}):
        srv.set_constraints(lifted)
    assert Config.load().constraints == c, "refused and lifted values change nothing"


def test_the_command_line_checks_what_the_human_types(home, capsys):
    assert cli.main(["constraints", "set", "key=D minor", "tempo_range=80,120", "allowed_slots=synth 1, drum 2", "allow_master=no", "max_polyphony=5"]) == 0
    c = Config.load().constraints
    assert c.key == "D minor" and c.tempo_range == [80.0, 120.0] and c.allowed_slots == ["synth 1", "drum 2"] and c.allow_master is False and c.max_polyphony == 5
    capsys.readouterr()
    for typo, words in {"alow_master=no": "unknown constraint", "key=H major": "cannot parse key", "max_polyphony=9": "1 to 8", "allow_master=maybe": "true or false",
                        "allowed_slots=synth 9": "synth 1", "tempo=fast": "takes numbers", "tempo=nan": "takes numbers", "tempo_range=80,inf": "takes numbers"}.items():
        assert cli.main(["constraints", "set", typo]) == 2
        assert words in capsys.readouterr().err, typo
    assert Config.load().constraints == c
    assert cli.main(["constraints", "set", "key=none", "tempo_range=none", "max_polyphony=none"]) == 0
    c = Config.load().constraints
    assert c.key is None and c.tempo_range is None and c.max_polyphony == Constraints().max_polyphony and c.allowed_slots == ["synth 1", "drum 2"]


def test_limits_that_leave_no_tempo_are_refused_on_the_command_line_too(home, capsys):
    assert cli.main(["constraints", "set", "tempo_range=100,120", "tempo=96"]) == 2
    assert "outside tempo_range 100 to 120" in capsys.readouterr().err and Config.load().constraints == Constraints()


@pytest.mark.parametrize("damage", ['{"mode": "guided", "constraints": {"allow_master": fal', '{"mode": "Guided"}', '{"mode": "guided", "constraints": {"allow_master": "false"}}', '["guided"]', "",
                                    '{"mode": "guided", "constraints": {"tempo": 96, "tempo_range": [100, 120]}}', '{"mode": "guided", "constraints": {"max_take_seconds": NaN}}'])
def test_damaged_settings_never_open_the_field(home, capsys, damage):
    """The defaults lift every limit, so a settings file the bridge cannot trust stops it until the human repairs it."""
    path = os.path.join(home, "config.json")
    with open(path, "w") as f:
        f.write(damage)
    for look in (srv.sounds, lambda: srv.describe_sound("synth", 1, "x", is_now="x")):
        with contextlib.suppress(ToolError):            # these may answer or wait for the repair, but the file stays where it is
            look()
    for call in (lambda: srv.set_master({"drive": 1}), lambda: srv.play({"tempo": 100, "notes": []}), srv.get_status, lambda: srv.soundcheck(["synth 1"])):
        with pytest.raises(ToolError, match="settings in .* are damaged.*op-bridge mode guided"):
            call()
    assert cli.main(["constraints", "show"]) == 2 and "are damaged" in capsys.readouterr().err and open(path).read() == damage, "nothing wrote over it"
    assert cli.main(["mode", "guided"]) == 0
    cfg = Config.load()
    assert cfg.guided() and all(getattr(cfg.constraints, k) for k in Constraints.__dataclass_fields__ if k.startswith("allow_"))
    kept = glob.glob(path + ".damaged-*")
    assert len(kept) == 1 and open(kept[0]).read() == damage and kept[0] in capsys.readouterr().err
    with open(path, "w") as f:
        f.write(damage)
    assert cli.main(["constraints", "clear"]) == 0 and Config.load().guided(), "nobody asked for freeform"


def test_a_repair_keeps_the_limits_that_can_be_read(home, capsys):
    with open(os.path.join(home, "config.json"), "w") as f:
        json.dump({"mode": "guided", "palette": {"synth 1": {"description": "glass"}}, "constraints": {"key": "D minor", "allow_mixer": False, "tempo_range": [120, 100]}, "an_old_setting": 3}, f)
    assert cli.main(["mode", "guided"]) == 0 and "tempo_range low 120 is above high 100" in capsys.readouterr().err
    cfg = Config.load()
    assert (cfg.constraints.key, cfg.constraints.allow_mixer, cfg.constraints.tempo_range, cfg.palette["synth 1"]["description"]) == ("D minor", False, None, "glass")
    assert cli.main(["constraints", "clear"]) == 0 and Config.load().constraints == Constraints() and Config.load().guided()


def test_a_repair_keeps_the_mode_the_file_names(home, capsys):
    """Clearing a bad limit is no wish to be guided; only a mode nobody can read becomes guided."""
    path = os.path.join(home, "config.json")
    for mode, after in (("freeform", "freeform"), ("guided", "guided"), ("Freeform", "guided")):
        with open(path, "w") as f:
            json.dump({"mode": mode, "midi_channel": 5, "constraints": {"max_polyphony": 12}}, f)
        assert cli.main(["constraints", "clear"]) == 0 and f"in {after} mode" in capsys.readouterr().err
        cfg = Config.load()
        assert (cfg.mode, cfg.midi_channel, cfg.constraints) == (after, 5, Constraints())


def test_a_hanging_note_can_be_silenced_with_damaged_settings(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    with open(os.path.join(home, "config.json"), "w") as file:
        file.write('{"mode": "guided", "constraints": {"max_polyphony": 12}}')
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
