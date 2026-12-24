"""Path confinement for remote use: when the server is confined (on with --public), the tools that take a file path read
only under OP_BRIDGE_HOME, where every session's takes, seeds, samples and backups live. Over stdio nothing changes.
Real tool functions on a temporary home; no test opens the device."""
import os

import numpy as np
import pytest
import uvicorn
import soundfile as sf

from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import cli, listener as L, server as srv, session
from op_bridge.session import Config, session_dir


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    monkeypatch.setattr(srv, "CONFINED", False)
    return str(d)


def _wav(path, seconds=1.0, sr=44100):
    t = np.arange(int(seconds * sr)) / sr
    x = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(path, np.stack([x, x], axis=1), sr, subtype="FLOAT")
    return str(path)


def test_confined_tools_refuse_files_outside_home_and_still_read_the_sessions(home, tmp_path, monkeypatch):
    outside = _wav(tmp_path / "outside.wav")
    d = session_dir(Config.load().current_session)
    inside = _wav(os.path.join(d, "takes", "take-in.wav"))
    session.write_json(os.path.join(d, "takes", "take-in.json"), {"id": "take-in", "kind": "take", "score": {}, "analysis": {}, "wav": inside})
    monkeypatch.setattr(srv, "CONFINED", True)
    assert srv.get_status()["file_access"].startswith("confined")
    refused = [lambda: srv.author_sampler_preset(outside, "x"),
               lambda: srv.sample_from_take(outside, 0.0, 0.5),
               lambda: srv.listen_to_take(outside, seconds=1),
               lambda: srv.speech_intelligibility("take-in", speech_wav=outside),
               lambda: srv.stream_to_tape(wav_path=outside),
               lambda: srv.measure_take(outside),                           # by path through the shared lookup
               lambda: srv.view_spectrogram(outside),
               lambda: srv.view_spectrogram(outside, log_frequency=True),
               lambda: srv.hear_take(outside),
               lambda: srv.author_sampler_preset("/etc/does-not-exist.wav", "x"),          # no probing for files either
               lambda: srv.sample_from_take(os.path.join(home, "..", "outside.wav"), 0.0, 0.5)]   # nor walking up out of home
    for call in refused:
        with pytest.raises(ToolError, match="outside OP_BRIDGE_HOME"):
            call()
    assert srv.JOBS.running() == [] and "library" not in srv.sounds(), "nothing was started or made"
    # a symlink inside home that points outside is refused as well: the real path counts
    link = os.path.join(d, "samples", "link.wav")
    os.symlink(outside, link)
    with pytest.raises(ToolError, match="outside OP_BRIDGE_HOME"):
        srv.sample_from_take(link, 0.0, 0.5)
    # inside home everything still works, by id and by path
    assert srv.sample_from_take("take-in", 0.0, 0.5)["seconds"] == 0.5
    assert srv.sample_from_take(inside, 0.0, 0.5)["source"] == os.path.realpath(inside)
    assert srv.author_sampler_preset(inside, "ok")["sound"] == "ok"
    assert srv.measure_take("take-in")["seconds"] == 1.0 and srv.measure_take(inside)["wav"] == os.path.realpath(inside)
    heard = []
    monkeypatch.setattr(L, "listen", lambda home_, source, report_dir, **kw: heard.append(source) or {"model_invoked": False})
    out = srv.listen_to_take(inside, seconds=1)
    assert srv.cancel_job(out["job_id"])["status"] == "done" and heard == [os.path.realpath(inside)], "a path under home reaches the listener as before"
    with pytest.raises(ToolError, match="no WAV at"):
        srv.sample_from_take(os.path.join(d, "takes", "missing.wav"), 0.0, 0.5)


def test_unconfined_stdio_behaviour_is_unchanged(home, tmp_path):
    outside = _wav(tmp_path / "outside.wav")
    assert srv.get_status()["file_access"].startswith("unconfined")
    assert srv.sample_from_take(outside, 0.0, 0.5)["source"] == outside
    assert srv.author_sampler_preset(outside, "free")["sound"] == "free"
    with pytest.raises(ToolError, match="FileNotFoundError"):
        srv.author_sampler_preset(str(tmp_path / "missing.wav"), "x")


def test_the_switch_follows_public_unless_set_on_the_command_line(monkeypatch):
    served = []
    monkeypatch.setattr(srv._server, "run", lambda **kw: served.append(kw))
    monkeypatch.setattr(srv._server, "streamable_http_app", lambda **kw: served.append(kw))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served[-1].update(kw))
    monkeypatch.setattr(srv, "end_well", lambda **kw: None)         # it is for a process that is nothing but the server
    monkeypatch.setattr(srv, "CONFINED", False)
    srv.run("stdio")
    assert srv.CONFINED is False
    srv.run("streamable-http", path_secret="s", public=True)
    assert srv.CONFINED is True and served[-1]["transport_security"] is not None and served[-1]["streamable_http_path"] == "/s/mcp" and served[-1]["timeout_graceful_shutdown"] == 1
    srv.run("streamable-http", path_secret="s", public=True, confine=False)
    assert srv.CONFINED is False
    srv.run("stdio", confine=True)
    assert srv.CONFINED is True
    # the command line passes the three-way flag through
    calls = []
    monkeypatch.setattr(srv, "run", lambda *a, **kw: calls.append((a, kw)))
    assert cli.main(["serve", "--http", "--public", "--path-secret", "auto"]) == 0 and calls[-1][1] == {"confine": None}
    assert cli.main(["serve", "--http", "--public", "--path-secret", "auto", "--no-confine-paths"]) == 0 and calls[-1][1] == {"confine": False}
    assert cli.main(["serve", "--confine-paths"]) == 0 and calls[-1][0][0] == "stdio" and calls[-1][1] == {"confine": True}
    with pytest.raises(SystemExit):
        cli.main(["serve", "--http", "--public"])    # still refused without a secret
