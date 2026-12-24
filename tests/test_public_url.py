"""A server behind a tunnel that is told the tunnel's address (--public-url) keeps the SDK's Host and Origin checks on: it
answers requests for that host or this computer's own, and of those that name an Origin only the ones it knows, and it
says by name whom it refused. --public, the fallback, still answers anyone. Real requests against the app as it is
served; no test opens the device or a port."""
import logging

import pytest
import uvicorn
from starlette.testclient import TestClient

from op_bridge import cli, server as srv

SECRET = "a-secret-nobody-could-guess"
TUNNEL = "field-tunnel.example.com"
HELLO = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "a test", "version": "1"}}}


def named(caplog) -> list[str]:
    """The lines in which the server says whom it refused."""
    return [r.getMessage() for r in caplog.records if r.name == "op_bridge.refused"]


def kept_out_of_the_log(caplog) -> bool:
    """The path holds the secret, and a log is read by others. Every line of every logger counts, but for those of the test's
    own client, which logs the requests it sends."""
    return not any(SECRET in r.getMessage() for r in caplog.records if not r.name.startswith("httpx"))


@pytest.fixture
def served(monkeypatch):
    """What `op-bridge serve --http` with these arguments would answer to a request with these headers, as its status."""
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    monkeypatch.setattr(srv, "end_well", lambda **kw: None)         # it is for a process that is nothing but the server
    monkeypatch.setattr(srv, "_leave", lambda: None)
    monkeypatch.setattr(srv, "CONFINED", srv.CONFINED)              # serving over HTTP confines the file paths, which is not for the tests that follow

    def ask(arguments: list[str], host: str, origin: str | list[str] | None = None, path: str = f"/{SECRET}/mcp", method: str = "POST", **more: str) -> int:
        assert cli.main(["serve", "--http", "--path-secret", SECRET, *arguments]) == 0
        origins = [origin] if isinstance(origin, str) else origin or []
        headers = [("host", host), ("accept", "application/json, text/event-stream"), *(("origin", o) for o in origins), *more.items()]
        with TestClient(apps[-1]) as client:
            return client.request(method, path, json=HELLO if method == "POST" else None, headers=headers).status_code
    return ask


def test_the_address_as_the_headers_name_it():
    for given, address in (("https://Field-Tunnel.Example.com/", "https://field-tunnel.example.com"), ("field-tunnel.example.com", "https://field-tunnel.example.com"),
                           ("https://field-tunnel.example.com:443", "https://field-tunnel.example.com"), ("https://field-tunnel.example.com:8443", "https://field-tunnel.example.com:8443"),
                           ("http://192.168.1.20:8765", "http://192.168.1.20:8765"), ("http://[::1]:80/", "http://[::1]"), (" https://a.ngrok.app ", "https://a.ngrok.app"),
                           # as a header has it, which is what the checks compare with: no dot at the end, xn-- for other letters, the short form of an IPv6 address
                           ("https://field-tunnel.example.com.", "https://field-tunnel.example.com"), ("https://bücher.example", "https://xn--bcher-kva.example"),
                           ("https://[0:0:0:0:0:0:0:1]:8443", "https://[::1]:8443")):
        assert srv.public_address(given) == address
    for wrong in ("", " ", "https://", "ftp://field.example.com", "https://field.example.com/mcp", "https://field.example.com/?a=1", "https://me:word@field.example.com",
                  "https://*.trycloudflare.com", "https://field.example.com:port", "https://field.example.com:99999", "https://field.example.com#top",
                  "https://field.example.com:0", "https://a b.example.com", "https://a,b.example.com", "https://<YOUR-TUNNEL-HOST>", "https://field\\evil.example.com",
                  "https://field..example.com", "https://-field.example.com", "https://[::1", "https://[field]", "null", "chrome-extension://abcdef",
                  "https://field.example.com\x1b[31m", "https://field.example.com;touch /tmp/x"):
        with pytest.raises(ValueError, match="not an address"):
            srv.public_address(wrong)


def test_what_the_checks_let_through():
    sec = srv.checks_for("https://Field-Tunnel.example.com", ["https://app.example.com/", "https://claude.ai"])
    assert sec.enable_dns_rebinding_protection is True
    assert sec.allowed_hosts == [TUNNEL, TUNNEL + ":443", "127.0.0.1:*", "localhost:*", "[::1]:*", "127.0.0.1", "localhost", "[::1]"]
    assert sec.allowed_origins == ["https://" + TUNNEL, "https://claude.ai", "https://claude.com", "https://chatgpt.com", "https://app.example.com",
                                   "http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*", "http://127.0.0.1", "http://localhost", "http://[::1]"]
    assert srv.checks_for("http://192.168.1.20:8765").allowed_hosts[:2] == ["192.168.1.20:8765", "127.0.0.1:*"], "a port that was given is the only one"
    with pytest.raises(ValueError):
        srv.checks_for("https://" + TUNNEL, ["app.example.com/path"])


def test_only_the_tunnel_and_this_computer_are_answered(served, caplog):
    behind = ["--public-url", "https://" + TUNNEL]
    with caplog.at_level(logging.DEBUG):
        for host in (TUNNEL, TUNNEL + ":443", "127.0.0.1:8765", "localhost:8765", "[::1]:8765", "localhost", "127.0.0.1"):
            assert served(behind, host) == 200, host
        assert named(caplog) == [], "nobody was refused"
        for host in ("evil.example.com", TUNNEL + ".evil.example.com", "evil-" + TUNNEL, TUNNEL + ":8443", "192.168.1.20:8765", "FIELD-TUNNEL.example.com"):
            assert served(behind, host) == 421, host
            assert f"Host '{host}'" in named(caplog)[-1] and "--public-url names " + TUNNEL in named(caplog)[-1]
    assert kept_out_of_the_log(caplog)


def test_an_origin_must_be_known_and_a_refused_one_is_named(served, caplog):
    behind = ["--public-url", "https://" + TUNNEL]
    with caplog.at_level(logging.DEBUG):
        assert served(behind, TUNNEL) == 200, "a client that is no web page names no Origin"
        for origin in ("https://" + TUNNEL, "https://claude.ai", "https://claude.com", "https://chatgpt.com", "http://localhost:6274", "http://127.0.0.1:6274", "http://localhost"):
            assert served(behind, TUNNEL, origin) == 200, origin
        assert named(caplog) == []
        for origin in ("https://evil.example.com", "https://claude.ai.evil.example.com", "http://claude.ai", "https://app.example.com",
                       "http://" + TUNNEL, "http://localhost.evil.example.com:8080"):
            assert served(behind, TUNNEL, origin) == 403, origin
            assert f"Origin '{origin}'" in named(caplog)[-1] and f"--allow-origin {origin}" in named(caplog)[-1]
        assert served(behind, TUNNEL, "null") == 403 and "Origin 'null'" in named(caplog)[-1] and "--allow-origin" not in named(caplog)[-1], "a page without an address of its own"
        before = len(named(caplog))
        more = [*behind, "--allow-origin", "https://App.example.com/", "--allow-origin", "https://other.example.com:8443"]
        assert served(more, TUNNEL, "https://app.example.com") == 200 and served(more, TUNNEL, "https://other.example.com:8443") == 200
        assert served(more, TUNNEL, "https://other.example.com") == 403 and len(named(caplog)) == before + 1
        assert served(more, "evil.example.com", "https://claude.ai") == 421, "the Host is checked first, whoever asks"
    assert kept_out_of_the_log(caplog)


def test_the_flag_is_named_only_for_an_origin_it_takes(served, caplog):
    """The line is read by whoever runs the server, who may copy the command out of it: what a stranger sent is in it only as
    Python writes a string, never as a flag that is refused or that says more than an address."""
    behind = ["--public-url", "https://" + TUNNEL]
    with caplog.at_level(logging.WARNING, logger="op_bridge.refused"):
        for origin in ("chrome-extension://abcdef", "vscode-webview://abcdef", "https://evil.example.com;touch /tmp/x", "https://evil.example.com/path",
                       "https://Evil.example.com", "https://evil.example.com:443", "https://evil.example.com$(id)", "https://" + "a" * 300 + ".example.com/x"):
            assert served(behind, TUNNEL, origin) == 403, origin
            assert f"Origin {origin[:200]!r}" in named(caplog)[-1] and "--allow-origin" not in named(caplog)[-1], origin
        long = "https://" + ".".join(["a" * 60] * 4)           # a name as long as a name may be: the flag is not cut short
        assert served(behind, TUNNEL, long) == 403 and named(caplog)[-1].endswith("--allow-origin " + long) and served([*behind, "--allow-origin", long], TUNNEL, long) == 200
        before = len(named(caplog))
        assert served(behind, TUNNEL, ["https://evil.example.com", "https://claude.ai"]) == 403, "the SDK goes by the first Origin of two"
        assert len(named(caplog)) == before + 1 and "Origin 'https://evil.example.com'" in named(caplog)[-1], "and so does the line"
        assert served(behind, TUNNEL, ["https://claude.ai", "https://evil.example.com"]) == 200 and len(named(caplog)) == before + 1


def test_every_kind_of_request_is_checked(served, caplog):
    behind = ["--public-url", "https://" + TUNNEL]
    with caplog.at_level(logging.WARNING, logger="op_bridge.refused"):
        for method in ("GET", "DELETE", "PUT"):
            assert served(behind, "evil.example.com", method=method) == 421, method
            assert served(behind, TUNNEL, "https://evil.example.com", method=method) == 403, method
        modern = {"mcp-protocol-version": "2026-07-28"}            # the requests without a session, which the SDK answers on another way
        assert served(behind, "evil.example.com", **modern) == 421 and served(behind, TUNNEL, "https://evil.example.com", **modern) == 403
        assert len(named(caplog)) == 8, "each of them is named"


def test_an_address_that_is_empty_is_an_error_and_not_a_server_without_the_checks(monkeypatch, capsys):
    """`--public-url "$TUNNEL"` with the variable unset: it must not start as if the flag were not there."""
    calls = []
    monkeypatch.setattr(srv, "run", lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(srv, "end_well", lambda **kw: None)
    for empty in (["--public-url", ""], ["--public-url="], ["--public-url", " "], ["--public-url", TUNNEL, "--allow-origin", ""]):
        for rest in ([], ["--host", "0.0.0.0"]):
            with pytest.raises(SystemExit):
                cli.main(["serve", "--http", "--path-secret", "auto", *rest, *empty])
            assert "not an address" in capsys.readouterr().err, empty
    with pytest.raises(SystemExit):
        cli.main(["serve", "--http", "--path-secret", "auto", "--public", "--public-url", ""])
    assert "use one of them" in capsys.readouterr().err
    assert calls == [], "nothing was served"
    monkeypatch.undo()
    for both in ({"public_url": ""}, {"public": True, "public_url": "https://" + TUNNEL}):          # nor for who calls the server without the command line
        monkeypatch.setattr(srv, "_leave", lambda: None)
        monkeypatch.setattr(srv, "CONFINED", srv.CONFINED)
        with pytest.raises(ValueError):
            srv.run("streamable-http", path_secret=SECRET, **both)


def test_what_is_not_a_refusal_of_the_checks_is_not_named(served, caplog):
    with caplog.at_level(logging.WARNING, logger="op_bridge.refused"):
        assert served(["--public-url", "https://" + TUNNEL], TUNNEL, path="/a-wrong-guess/mcp") == 404
        assert served(["--public-url", "https://" + TUNNEL], "evil.example.com", path="/a-wrong-guess/mcp") == 404, "without the secret, nothing is told"
    assert named(caplog) == []


def test_public_alone_still_answers_anyone_and_a_local_server_only_itself(served):
    assert served(["--public"], "anything.example.com") == 200 and served(["--public"], "anything.example.com", "https://evil.example.com") == 200
    assert served([], "127.0.0.1:8765") == 200 and served([], "127.0.0.1:8765", "http://localhost:6274") == 200
    assert served([], TUNNEL) == 421 and served([], "127.0.0.1:8765", "https://claude.ai") == 403, "what the SDK checks by itself for this computer is unchanged"


def test_the_command_line_takes_the_address_and_says_the_connector_url(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(srv, "run", lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(srv, "end_well", lambda **kw: None)
    assert cli.main(["serve", "--http", "--path-secret", "auto", "--public-url", "Field-Tunnel.example.com", "--allow-origin", "https://app.example.com/"]) == 0
    (transport, host, port, secret, public), kw = calls[-1]
    assert (transport, host, port, public) == ("streamable-http", "127.0.0.1", 8765, False) and len(secret) >= cli.MIN_SECRET
    assert kw == {"confine": None, "public_url": "https://" + TUNNEL, "allow_origins": ["https://app.example.com"]}
    assert f"https://{TUNNEL}/{secret}/mcp" in capsys.readouterr().err, "the URL to give the connector"
    for refused, why in ((["--http", "--public-url", TUNNEL], "--path-secret"),                                         # a tunnel reaches it: it needs the secret
                         (["--http", "--public-url", TUNNEL, "--path-secret", "field"], "--path-secret"),
                         (["--http", "--public-url", TUNNEL, "--public", "--path-secret", "auto"], "use one of them"),
                         (["--http", "--allow-origin", "https://app.example.com"], "--public-url"),
                         (["--http", "--public", "--path-secret", "auto", "--allow-origin", "https://app.example.com"], "--public-url"),
                         (["--public-url", TUNNEL, "--path-secret", "auto"], "--http"),
                         (["--http", "--public-url", "https://field.example.com/mcp", "--path-secret", "auto"], "without a path"),
                         (["--http", "--public-url", TUNNEL, "--path-secret", "auto", "--allow-origin", "https://*.example.com"], "not an address")):
        with pytest.raises(SystemExit):
            cli.main(["serve", *refused])
        assert why in capsys.readouterr().err, refused
    assert len(calls) == 1, "nothing else was served"
