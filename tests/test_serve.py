"""The server is reached over stdio alone, by the program that starts it on the Mac: nothing on the command line opens a port."""
import pytest

from op_bridge import cli, server as srv


def test_serve_takes_no_option_that_would_let_another_computer_in(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(srv, "end_well", lambda: calls.append("end_well"))
    monkeypatch.setattr(srv, "run", lambda: calls.append("run"))
    assert cli.main(["serve"]) == 0 and calls == ["end_well", "run"]
    for gone in (["--http"], ["--host", "0.0.0.0"], ["--port", "8765"], ["--public"], ["--path-secret", "auto"], ["--confine-paths"]):
        with pytest.raises(SystemExit):
            cli.main(["serve", *gone])
        assert "unrecognized arguments" in capsys.readouterr().err
    assert calls == ["end_well", "run"], "nothing was served"
