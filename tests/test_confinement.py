"""Path confinement: when the server is confined (on over HTTP), the tools that take a file path read only under
OP_BRIDGE_HOME, where every session's takes, seeds, samples and backups live. Over stdio nothing changes. A server that
others can reach needs a secret in its URL that nobody could guess, and logs no line that holds it.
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


def test_a_record_that_points_out_of_home_is_no_way_around_the_limit(home, tmp_path, monkeypatch):
    """A take streamed from a file elsewhere over stdio keeps that file's path in its record, and a record could be put there by hand."""
    outside = _wav(tmp_path / "outside.wav")
    d = session_dir(Config.load().current_session)
    inside = _wav(os.path.join(d, "takes", "take-in.wav"))
    session.write_json(os.path.join(d, "takes", "take-in.json"), {"id": "take-in", "kind": "input", "score": {}, "analysis": {}, "wav": inside, "speech_wav": outside})
    session.write_json(os.path.join(d, "takes", "take-out.json"), {"id": "take-out", "kind": "take", "score": {}, "analysis": {}, "wav": outside})
    os.symlink(outside, os.path.join(d, "takes", "take-link.wav"))          # an id whose file is a link out of home
    assert srv.measure_take("take-out")["wav"] == outside and srv.speech_intelligibility("take-in")["speech_wav"] == outside, "unconfined, as before"
    monkeypatch.setattr(srv, "CONFINED", True)
    monkeypatch.setattr(L, "listen", lambda home_, source, report_dir, **kw: pytest.fail("the listener was given a file outside home"))
    refused = [lambda: srv.measure_take("take-out"),
               lambda: srv.hear_take("take-out"),
               lambda: srv.sample_from_take("take-out", 0.0, 0.5),
               lambda: srv.listen_to_take("take-out", seconds=1),
               lambda: srv.view_spectrogram("take-out", log_frequency=True),
               lambda: srv.speech_intelligibility("take-in"),
               lambda: srv.measure_take("take-link")]
    for call in refused:
        with pytest.raises(ToolError, match="outside OP_BRIDGE_HOME"):
            call()
    assert srv.JOBS.running() == [] and os.listdir(os.path.join(d, "samples")) == [], "nothing was started or cut"
    assert srv.measure_take("take-in")["seconds"] == 1.0 and srv.speech_intelligibility("take-in", speech_wav=inside)["stoi"] > 0.9, "what lies in home is read as before"


def test_http_serving_is_confined_unless_set_on_the_command_line(monkeypatch):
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
    assert served[-1]["access_log"] is False, "a line for each request would write the secret, the only key, into a log"
    srv.CONFINED = False
    srv.run("streamable-http")
    assert srv.CONFINED is True, "a local HTTP server is confined too: a forwarded port or a tunnel that rewrites the Host header reaches it"
    assert served[-1]["transport_security"] is None and served[-1]["streamable_http_path"] == "/mcp" and served[-1]["access_log"] is True
    srv.run("streamable-http", path_secret="s", public=True, confine=False)
    assert srv.CONFINED is False
    srv.run("streamable-http", confine=False)
    assert srv.CONFINED is False
    srv.run("stdio", confine=True)
    assert srv.CONFINED is True
    # the command line passes the three-way flag through
    calls = []
    monkeypatch.setattr(srv, "run", lambda *a, **kw: calls.append((a, kw)))
    assert cli.main(["serve", "--http", "--public", "--path-secret", "auto"]) == 0 and calls[-1][1] == {"confine": None}
    assert cli.main(["serve", "--http", "--public", "--path-secret", "auto", "--no-confine-paths"]) == 0 and calls[-1][1] == {"confine": False}
    assert cli.main(["serve", "--http"]) == 0 and calls[-1][0][:4] == ("streamable-http", "127.0.0.1", 8765, None) and calls[-1][1] == {"confine": None}
    assert cli.main(["serve", "--confine-paths"]) == 0 and calls[-1][0][0] == "stdio" and calls[-1][1] == {"confine": True}
    with pytest.raises(SystemExit):
        cli.main(["serve", "--http", "--public"])    # still refused without a secret


def test_a_server_others_can_reach_needs_a_secret_nobody_could_guess(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(srv, "run", lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(srv, "end_well", lambda **kw: None)
    for refused in (["--public"], ["--host", "0.0.0.0"], ["--host", "192.168.1.20"],             # no secret at all
                    ["--public", "--path-secret", "field"], ["--host", "0.0.0.0", "--path-secret", "field"]):     # one that is guessed
        with pytest.raises(SystemExit):
            cli.main(["serve", "--http", *refused])
        assert "--path-secret" in capsys.readouterr().err
    assert calls == [], "nothing was served"
    assert cli.main(["serve", "--http", "--host", "0.0.0.0", "--path-secret", "auto"]) == 0
    secret = calls[-1][0][3]
    assert len(secret) >= cli.MIN_SECRET and calls[-1][0][1] == "0.0.0.0" and f"/{secret}/mcp" in capsys.readouterr().err
    assert cli.main(["serve", "--http", "--public", "--path-secret", "a-secret-of-my-own-making"]) == 0 and calls[-1][0][3] == "a-secret-of-my-own-making"
    for local in ("127.0.0.1", "localhost", "::1"):          # only this computer reaches these, and the SDK checks the Host and Origin headers there
        assert cli.main(["serve", "--http", "--host", local]) == 0 and calls[-1][0][3] is None
    assert cli.main(["serve", "--http", "--path-secret", "field"]) == 0 and calls[-1][0][3] == "field"
