"""Sign-in for a server others can reach (serve --http --oauth): the whole HTTP app as the SDK and signin.py build it, driven
in-process the way a client and a browser drive it. No test opens a port or the device, and none has seen claude.ai: what
Claude's own connector makes of this server is for a person to try through a tunnel (docs/setup.md)."""
import base64
import hashlib
import logging
import re
import secrets
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
import uvicorn
from mcp import Client
from mcp.client.auth import OAuthClientProvider
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import AuthorizationCodeResult, OAuthClientMetadata
from starlette.testclient import TestClient

from op_bridge import cli, server as srv, signin

URL = "https://bridge.example.com"
CLAUDE = "https://claude.ai/api/mcp/auth_callback"
INITIALIZE = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}}


@pytest.fixture
def bridge():
    """The app behind a tunnel at URL, with a terminal that keeps its lines and a clock the test moves."""
    said, now = [], [time.time()]
    door = signin.SignIn(URL, say=said.append, clock=lambda: now[0])
    with TestClient(srv._signin_app(door, "127.0.0.1", srv.checks_for(URL)), base_url=URL, follow_redirects=False) as c:
        yield SimpleNamespace(door=door, c=c, said=said, now=now)


def _register(c, **metadata):
    return c.post("/register", json={"client_name": "Claude", "redirect_uris": [CLAUDE], "token_endpoint_auth_method": "none", **metadata})


def _ask(b, client, verifier="v" * 43, **params):
    """The authorization request a client sends the browser to; the answer is the redirect to the page that asks for the code."""
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    return b.c.get("/authorize", params={"client_id": client["client_id"], "redirect_uri": client["redirect_uris"][0], "response_type": "code",
                                         "code_challenge": challenge, "code_challenge_method": "S256", "state": "state-of-the-client", "resource": URL + "/mcp", **params})


def _request(asked) -> str:
    where = urlsplit(asked.headers["location"])
    assert asked.status_code == 302 and (where.scheme, where.netloc, where.path) == ("https", "bridge.example.com", "/signin")
    return parse_qs(where.query)["request"][0]


def _code(b, number=None) -> str:
    """The one-time code as the terminal shows it, of the latest request or of the one with this number."""
    lines = [m for line in b.said if (m := re.match(r"sign-in request (\d+): code (\w{4}-\w{4}) ", line)) and number in (None, int(m[1]))]
    return lines[-1][2]


def _answer(response) -> dict:
    """What the browser carries back to the client: the query of the redirect."""
    assert response.status_code == 302 and response.headers["location"].startswith(CLAUDE + "?")
    return {k: v[0] for k, v in parse_qs(urlsplit(response.headers["location"]).query).items()}


def _sign_in(b, verifier="v" * 43, **metadata):
    client = _register(b.c, **metadata).json()
    request = _request(_ask(b, client, verifier))
    back = _answer(b.c.post("/signin", data={"request": request, "code": _code(b)}))
    secret = {"client_secret": client["client_secret"]} if client.get("client_secret") else {}
    tokens = b.c.post("/token", data={"grant_type": "authorization_code", "code": back["code"], "redirect_uri": CLAUDE, "client_id": client["client_id"],
                                      "code_verifier": verifier, "resource": URL + "/mcp", **secret})
    assert tokens.status_code == 200, tokens.text
    return client, tokens.json(), back


def _mcp(b, token=None):
    headers = {"accept": "application/json, text/event-stream"} | ({"authorization": f"Bearer {token}"} if token else {})
    return b.c.post("/mcp", json=INITIALIZE, headers=headers)


def _refresh(b, client, token):
    return b.c.post("/token", data={"grant_type": "refresh_token", "refresh_token": token, "client_id": client["client_id"]})


# --------------------------------------------------------------------------- the way in

def test_a_client_finds_the_sign_in_and_gets_in_with_the_code_from_the_terminal(bridge):
    b = bridge
    refused = _mcp(b)
    assert refused.status_code == 401, "Claude starts a sign-in on a 401 and on nothing else"
    assert f'resource_metadata="{URL}/.well-known/oauth-protected-resource/mcp"' in refused.headers["www-authenticate"]
    resource = b.c.get("/.well-known/oauth-protected-resource/mcp").json()
    assert resource["resource"] == URL + "/mcp", "the URL a person enters in Claude, path and all"
    assert resource["authorization_servers"] == [URL]
    md = b.c.get("/.well-known/oauth-authorization-server").json()
    assert md["issuer"] == URL and md["authorization_endpoint"] == URL + "/authorize" and md["token_endpoint"] == URL + "/token"
    assert md["registration_endpoint"] == URL + "/register" and md["code_challenge_methods_supported"] == ["S256"]
    assert md["authorization_response_iss_parameter_supported"] is True and "none" in md["token_endpoint_auth_methods_supported"]
    assert "client_id_metadata_document_supported" not in md, "it fetches no document from an address a stranger names, so Claude registers instead"

    client = _register(b.c).json()
    assert "client_secret" not in client, "Claude registers as a public client"
    asked = _ask(b, client)
    request = _request(asked)
    assert asked.headers["cache-control"] == "no-store"
    page = b.c.get(asked.headers["location"])
    assert page.status_code == 200 and "<b>Claude</b>" in page.text and "<b>claude.ai</b>" in page.text and "request 1" in page.text
    code = _code(b, 1)
    assert code not in page.text, "the code is on the terminal and nowhere else"

    back = _answer(b.c.post("/signin", data={"request": request, "code": f" {code.lower().replace('-', ' ')} "}))      # typed the way people type
    assert back["state"] == "state-of-the-client" and back["iss"] == md["issuer"] and set(back) == {"code", "state", "iss"}
    tokens = b.c.post("/token", data={"grant_type": "authorization_code", "code": back["code"], "redirect_uri": CLAUDE, "client_id": client["client_id"],
                                      "code_verifier": "v" * 43, "resource": URL + "/mcp"})
    assert tokens.status_code == 200 and tokens.headers["cache-control"] == "no-store"
    t = tokens.json()
    assert t["token_type"] == "Bearer" and t["expires_in"] == signin.ACCESS_S and len(t["access_token"]) >= 43 and len(t["refresh_token"]) >= 43

    assert _mcp(b, t["access_token"]).status_code == 200 and "op-bridge" in _mcp(b, t["access_token"]).text
    assert _mcp(b, t["access_token"] + "x").status_code == 401 and _mcp(b, t["refresh_token"]).status_code == 401
    assert b.c.post(f"/mcp?access_token={t['access_token']}", json=INITIALIZE).status_code == 401, "a token in the URL opens nothing"
    assert b.c.get("/signin", params={"request": request}).status_code == 410, "the request is answered: its page and its code are done"


@pytest.mark.anyio
async def test_the_sdks_own_client_signs_in_and_lists_the_tools():
    """The MCP SDK's OAuth client goes by the specification: it finds the metadata from the 401, registers, sends PKCE and
    the resource, checks the issuer of the answer, and refreshes. It stands in for a client this server has never met."""
    said, kept = [], {}
    door = signin.SignIn(URL, redirects=("https://client.example/callback",), say=said.append)
    app = srv._signin_app(door, "127.0.0.1", srv.checks_for(URL))

    class Storage:
        async def get_tokens(self): return kept.get("tokens")
        async def set_tokens(self, tokens): kept["tokens"] = tokens
        async def get_client_info(self): return kept.get("client")
        async def set_client_info(self, client): kept["client"] = client

    async def browser(authorization_url: str) -> None:
        """The person: follows the client to the page, reads the code off the terminal and types it in."""
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as web:
            asked = await web.get(authorization_url)
            request = parse_qs(urlsplit(asked.headers["location"]).query)["request"][0]
            code = next(m[1] for line in said if (m := re.search(r"code (\w{4}-\w{4}) ", line)))
            sent_back = await web.post(URL + "/signin", data={"request": request, "code": code})
            kept["answer"] = {k: v[0] for k, v in parse_qs(urlsplit(sent_back.headers["location"]).query).items()}

    async def callback() -> AuthorizationCodeResult:
        return AuthorizationCodeResult(**kept["answer"])

    auth = OAuthClientProvider(URL + "/mcp", OAuthClientMetadata(client_name="SDK client", redirect_uris=["https://client.example/callback"],
                                                                  token_endpoint_auth_method="none"), Storage(), browser, callback)
    async with app.router.lifespan_context(app), httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), auth=auth) as http:
        async with Client(streamable_http_client(URL + "/mcp", http_client=http)) as c:
            assert len((await c.list_tools()).tools) > 50
    assert kept["answer"]["iss"] == URL and kept["tokens"].refresh_token and kept["client"].client_secret is None
    assert any("code accepted" in line for line in said)


# --------------------------------------------------------------------------- guessing the code

def test_a_wrong_code_costs_a_try_and_the_fifth_closes_the_request(bridge):
    b = bridge
    client = _register(b.c).json()
    request = _request(_ask(b, client))
    for left in (4, 3, 2, 1):
        wrong = b.c.post("/signin", data={"request": request, "code": "AAAA-AAAA"})
        assert wrong.status_code == 401 and f"{left} {'tries' if left > 1 else 'try'} left" in wrong.text and "location" not in wrong.headers
    assert b.c.post("/signin", data={"request": request, "code": ""}).status_code == 200, "an empty field is no guess"
    back = _answer(b.c.post("/signin", data={"request": request, "code": "AAAA-AAAA"}))
    assert back == {"error": "access_denied", "error_description": "too many wrong codes", "state": "state-of-the-client", "iss": URL}
    assert b.c.post("/signin", data={"request": request, "code": _code(b)}).status_code == 410, "the right code comes too late"
    assert any("5 wrong codes" in line for line in b.said) and not any("AAAA" in line for line in b.said)


def test_ten_wrong_codes_pause_every_sign_in_until_ten_minutes_have_passed(bridge):
    b = bridge
    client = _register(b.c).json()
    for _ in range(2):                                  # two requests of a stranger, guessed at until they close
        request = _request(_ask(b, client))
        for _ in range(signin.TRIES):
            b.c.post("/signin", data={"request": request, "code": "2222-2222"})
    assert len(b.door.wrong) == signin.WRONG and any("paused" in line for line in b.said)
    mine = _request(_ask(b, client))
    paused = b.c.post("/signin", data={"request": mine, "code": _code(b)})
    assert paused.status_code == 429 and "paused" in paused.text and "location" not in paused.headers, "not even the right code is taken: a pause that guesses get through is none"
    assert b.door.waiting[mine].tries == signin.TRIES, "and it costs the request nothing"
    b.now[0] += signin.WRONG_S - 1
    assert b.c.post("/signin", data={"request": _request(_ask(b, client)), "code": _code(b)}).status_code == 429, "a second short of ten minutes"
    b.now[0] += 2
    assert _answer(b.c.post("/signin", data={"request": _request(_ask(b, client)), "code": _code(b)}))["code"] and not b.door.wrong


def test_a_code_opens_one_request_for_five_minutes(bridge):
    b = bridge
    client = _register(b.c).json()
    first, second = _request(_ask(b, client)), _request(_ask(b, client))
    assert first != second and len(first) >= 32 and _code(b, 1) != _code(b, 2)
    assert b.c.post("/signin", data={"request": second, "code": _code(b, 1)}).status_code == 401, "the code of another request is a wrong code"
    b.now[0] += signin.REQUEST_S + 1
    assert b.c.post("/signin", data={"request": first, "code": _code(b, 1)}).status_code == 410
    assert b.c.get("/signin", params={"request": first}).status_code == 410 and b.c.get("/signin").status_code == 410
    assert set(_code(b, 1) + _code(b, 2)) <= set(signin.CODE_ALPHABET + "-") and len(signin.CODE_ALPHABET) ** signin.CODE_LENGTH > 8e11


def test_cancel_sends_the_browser_back_with_a_refusal(bridge):
    b = bridge
    request = _request(_ask(b, _register(b.c).json()))
    back = _answer(b.c.post("/signin", data={"request": request, "code": _code(b), "cancel": "1"}))
    assert back["error"] == "access_denied" and back["iss"] == URL and "code" not in back
    assert b.c.post("/signin", data={"request": request, "code": _code(b)}).status_code == 410


def test_only_so_many_requests_wait_and_only_so_many_clients_are_kept(bridge):
    b = bridge
    client = _register(b.c).json()
    for _ in range(signin.WAITING):
        _request(_ask(b, client))
    full = _answer(_ask(b, client))
    assert full["error"] == "temporarily_unavailable" and len(b.door.waiting) == signin.WAITING
    assert sum("code " in line for line in b.said) == signin.WAITING, "a stranger cannot fill the terminal with codes"
    b.now[0] += signin.REQUEST_S + 1
    _request(_ask(b, client))
    for _ in range(signin.CLIENTS + 5):
        assert _register(b.c, client_name="another").status_code == 201
    assert len(b.door.clients) == signin.CLIENTS and client["client_id"] in b.door.clients, "the client a sign-in waits for is not the one dropped"
    assert _register(b.c, client_name="x" * signin.CLIENT_BYTES).status_code == 400


# --------------------------------------------------------------------------- where a sign-in may go

def test_a_sign_in_goes_back_only_to_claude_this_computer_or_an_address_named_at_the_start(bridge):
    b = bridge
    for elsewhere in ("https://evil.example/callback", "https://claude.ai.evil.example/api/mcp/auth_callback", "https://claude.ai/api/mcp/auth_callback/../../x",
                      "https://claude.ai/other", "http://claude.ai/api/mcp/auth_callback", "http://localhost.evil.example/cb", "http://127.0.0.1@evil.example/cb",
                      "http://evil.example#@localhost/", "http://localhost\\@evil.example/cb#x", "https://localhost/cb", "javascript:alert(1)", "claude://callback"):
        refused = _register(b.c, redirect_uris=[elsewhere])
        assert refused.status_code == 400 and refused.json()["error"] in ("invalid_redirect_uri", "invalid_client_metadata"), elsewhere
        assert _register(b.c, redirect_uris=[CLAUDE, elsewhere]).status_code == 400, "one bad address among good ones refuses the client"
    assert b.door.clients == {} and any("--oauth-redirect" in line and "evil.example" in line for line in b.said), "the terminal says what to start with, if it was yours"
    for fine in (CLAUDE, "https://claude.com/api/mcp/auth_callback", "http://localhost:3118/callback", "http://127.0.0.1:49152/callback", "http://[::1]:8000/cb"):
        assert _register(b.c, redirect_uris=[fine]).status_code == 201, fine

    client = _register(b.c).json()
    other = _ask(b, client, redirect_uri="https://evil.example/callback")
    assert other.status_code == 400 and "location" not in other.headers, "an address the client did not register is answered here, not there"
    assert _ask(b, client, client_id="nobody").status_code == 400 and b.door.waiting == {}
    assert _answer(_ask(b, client, resource="https://another.example/mcp"))["error"] == "invalid_target", "tokens are for this server only"
    assert _answer(_ask(b, client, code_challenge_method="plain"))["error"] == "invalid_request" and b.door.waiting == {}

    named = signin.SignIn(URL, redirects=("https://chat.example/connector/callback",), say=lambda line: None)
    with TestClient(srv._signin_app(named, "127.0.0.1", srv.checks_for(URL)), base_url=URL) as c:
        assert _register(c, redirect_uris=["https://chat.example/connector/callback"]).status_code == 201
        assert _register(c, redirect_uris=["https://chat.example/connector/other"]).status_code == 400


def test_the_page_says_who_asks_and_where_it_leads_and_can_be_neither_framed_nor_scripted(bridge):
    b = bridge
    local = _register(b.c, client_name='<img src=x onerror=alert(1)>"><script>alert(2)</script>', redirect_uris=["http://localhost:3118/callback"]).json()
    asked = _ask(b, local)
    page = b.c.get(asked.headers["location"])
    assert "<script" not in page.text and "<img" not in page.text and "&lt;img src=x onerror=alert(1)&gt;" in page.text
    assert "<b>localhost</b>" in page.text and "Any program on this computer" in page.text, "a loopback address proves nothing about who listens there"
    assert "\x1b" not in "".join(b.said)
    csp = page.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp and "script" not in csp and "unsafe" not in csp
    assert page.headers["x-frame-options"] == "DENY" and page.headers["cache-control"] == "no-store" and page.headers["referrer-policy"] == "no-referrer"
    assert "set-cookie" not in page.headers, "nothing rides along with a request another site forges: it needs the code like any other"
    style = re.search(r"<style>(.*?)</style>", page.text, re.S)[1]
    assert base64.b64encode(hashlib.sha256(style.encode()).digest()).decode() in csp, "the one style sheet the policy lets through is the page's own"
    hosted = b.c.get(_ask(b, _register(b.c).json()).headers["location"])
    assert "Any program on this computer" not in hosted.text and "<b>claude.ai</b>" in hosted.text


# --------------------------------------------------------------------------- codes and tokens

def test_an_authorization_code_needs_its_verifier_and_its_client_and_works_once(bridge):
    b = bridge
    client = _register(b.c).json()
    back = _answer(b.c.post("/signin", data={"request": _request(_ask(b, client, verifier="w" * 43)), "code": _code(b)}))
    swap = {"grant_type": "authorization_code", "code": back["code"], "redirect_uri": CLAUDE, "client_id": client["client_id"], "code_verifier": "w" * 43}
    assert b.c.post("/token", data=swap | {"code_verifier": "x" * 43}).json()["error"] == "invalid_grant", "PKCE: a code that was seen in passing is worth nothing"
    assert b.c.post("/token", data=swap | {"client_id": _register(b.c).json()["client_id"]}).json()["error"] == "invalid_grant"
    assert b.c.post("/token", data=swap | {"redirect_uri": "http://localhost:1/cb"}).json()["error"] == "invalid_request"
    tokens = b.c.post("/token", data=swap).json()
    assert _mcp(b, tokens["access_token"]).status_code == 200
    again = b.c.post("/token", data=swap)
    assert again.status_code == 400 and again.json()["error"] == "invalid_grant"
    assert _mcp(b, tokens["access_token"]).status_code == 401 and _refresh(b, client, tokens["refresh_token"]).json()["error"] == "invalid_grant", \
        "a code that comes back was copied: what it bought is taken away"

    late = _answer(b.c.post("/signin", data={"request": _request(_ask(b, client)), "code": _code(b)}))
    b.now[0] += signin.GRANT_CODE_S + 1
    assert b.c.post("/token", data=swap | {"code": late["code"], "code_verifier": "v" * 43}).json()["error"] == "invalid_grant"


def test_an_access_token_lasts_an_hour_and_a_refresh_token_is_replaced_with_every_use(bridge):
    b = bridge
    client, first, _ = _sign_in(b)
    other, theirs, _ = _sign_in(b)
    b.now[0] += signin.ACCESS_S + 1
    assert _mcp(b, first["access_token"]).status_code == 401, "Claude refreshes on a 401"
    second = _refresh(b, client, first["refresh_token"])
    assert second.status_code == 200 and second.json()["refresh_token"] not in (first["refresh_token"], None)
    second = second.json()
    assert second["access_token"] != first["access_token"] and _mcp(b, second["access_token"]).status_code == 200
    assert _refresh(b, other, second["refresh_token"]).json()["error"] == "invalid_grant", "a refresh token is its client's"
    third = _refresh(b, client, second["refresh_token"]).json()
    assert _mcp(b, second["access_token"]).status_code == 200 and _mcp(b, third["access_token"]).status_code == 200, \
        "the access token before runs its hour out: a request that carries it may be under way"

    b.now[0] += signin.AGAIN_S + 1
    stolen = _refresh(b, client, first["refresh_token"])           # a replaced one comes back: from the client or from a thief, nobody can tell
    assert stolen.status_code == 400 and stolen.json()["error"] == "invalid_grant", "the error Claude takes as: sign in again"
    assert _mcp(b, second["access_token"]).status_code == 401 and _mcp(b, third["access_token"]).status_code == 401
    assert _refresh(b, client, third["refresh_token"]).json()["error"] == "invalid_grant" and _refresh(b, client, first["refresh_token"]).status_code == 400
    assert sum("has to connect once more" in line for line in b.said) == 1
    theirs = _refresh(b, other, theirs["refresh_token"]).json()
    assert _mcp(b, theirs["access_token"]).status_code == 200, "another sign-in is not touched"
    b.now[0] += signin.REFRESH_S + 1
    assert _refresh(b, other, theirs["refresh_token"]).json()["error"] == "invalid_grant"
    assert not (b.door.access or b.door.refresh or b.door.spent or b.door.codes or b.door.used_codes), "what has run out is forgotten"


def test_two_refreshes_that_cross_both_get_tokens_and_the_sign_in_stays(bridge):
    """Claude refreshes shortly before a token runs out and again on a 401, and may do both at once from two conversations. The
    second request then carries a refresh token that the first has just replaced."""
    b = bridge
    client, first, _ = _sign_in(b)
    one, two = _refresh(b, client, first["refresh_token"]), _refresh(b, client, first["refresh_token"])
    assert one.status_code == two.status_code == 200 and one.json()["refresh_token"] != two.json()["refresh_token"]
    assert _mcp(b, one.json()["access_token"]).status_code == 200 and _mcp(b, two.json()["access_token"]).status_code == 200
    assert not any("presented again" in line for line in b.said)
    b.c.post("/revoke", data={"token": one.json()["access_token"], "client_id": client["client_id"], "client_secret": ""})
    assert _refresh(b, client, first["refresh_token"]).json()["error"] == "invalid_grant", "a sign-in that was ended is not brought back within the grace"
    assert _mcp(b, two.json()["access_token"]).status_code == 401


def test_a_client_that_asks_for_scopes_is_let_in_without_any(bridge):
    b = bridge
    client = _register(b.c, scope="mcp").json()
    back = _answer(b.c.post("/signin", data={"request": _request(_ask(b, client, scope="mcp offline_access")), "code": _code(b)}))
    tokens = b.c.post("/token", data={"grant_type": "authorization_code", "code": back["code"], "redirect_uri": CLAUDE, "client_id": client["client_id"],
                                      "code_verifier": "v" * 43}).json()
    assert "scope" not in tokens and _mcp(b, tokens["access_token"]).status_code == 200
    assert _refresh(b, client, tokens["refresh_token"]).status_code == 200


def test_a_client_with_a_secret_needs_it_and_can_end_its_sign_in(bridge):
    b = bridge
    client, tokens, _ = _sign_in(b, token_endpoint_auth_method="client_secret_post")
    assert len(client["client_secret"]) >= 32
    assert b.c.post("/token", data={"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"], "client_id": client["client_id"]}).status_code == 401
    ended = b.c.post("/revoke", data={"token": tokens["refresh_token"], "client_id": client["client_id"], "client_secret": client["client_secret"]})
    assert ended.status_code == 200 and _mcp(b, tokens["access_token"]).status_code == 401 and not b.door.refresh


def test_a_restart_signs_everyone_out(bridge):
    b = bridge
    client, tokens, _ = _sign_in(b)
    fresh = signin.SignIn(URL, say=lambda line: None)
    with TestClient(srv._signin_app(fresh, "127.0.0.1", srv.checks_for(URL)), base_url=URL) as c:
        again = SimpleNamespace(c=c)
        assert _mcp(again, tokens["access_token"]).status_code == 401
        assert _refresh(again, client, tokens["refresh_token"]).status_code == 401, "the client is unknown too: it registers and signs in once more"


# --------------------------------------------------------------------------- what is written down

def test_neither_a_code_nor_a_token_is_logged_or_kept(bridge, caplog, capsys):
    b = bridge
    caplog.set_level(logging.INFO)
    client, tokens, back = _sign_in(b, verifier="pkce-verifier-" + "z" * 40)
    b.c.post("/signin", data={"request": _request(_ask(b, client)), "code": "9999-9999"})
    second = _refresh(b, client, tokens["refresh_token"]).json()
    _mcp(b, second["access_token"])
    b.c.get("/no/such/place%1b[2J%1b[H?token=" + second["access_token"])       # arrives decoded: escape sequences that would clear the screen
    code = _code(b, 1)
    request_lines = [line for line in b.said if re.match(r"\d\d:\d\d:\d\d ", line)]
    assert {line.split(" ", 1)[1] for line in request_lines} >= {"POST /register 201", "GET /authorize 302", "POST /signin 302", "POST /signin 401",
                                                                 "POST /token 200", "POST /mcp 200", "GET /no/such/place?[2J?[H 404"}
    assert not any("?" in line.replace("?[2J?[H", "") or "=" in line for line in request_lines), "no query, so no state and no request id"
    server_side = [r.getMessage() for r in caplog.records if not r.name.startswith("httpx")]         # httpx2 is the test's own client
    written = "\n".join(b.said + server_side) + "".join(capsys.readouterr())
    secrets_seen = [back["code"], tokens["access_token"], tokens["refresh_token"], second["access_token"], second["refresh_token"], back["state"],
                    "pkce-verifier", "9999", *b.door.waiting]
    assert not [s for s in secrets_seen if s in written]
    assert written.count(code) == 1 and written.count(code.replace("-", "")) == 0, "the one-time code is shown once, where the person reads it"
    kept = repr(b.door)
    assert not [s for s in (*secrets_seen[:5], code, code.replace("-", "")) if s in kept], "of codes and tokens the server keeps a hash"
    assert signin.plain("a\x1b]0;title\x07b\n" + "c" * 200, 20) == "a?]0;title?b?cccc..."


# --------------------------------------------------------------------------- the command line

def test_oauth_takes_a_public_https_address_and_no_secret_in_the_url(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(srv, "run", lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(srv, "end_well", lambda **kw: None)
    for refused, why in ((["--oauth", "--public-url", URL], "--http"),                                                      # stdio has no stranger
                         (["--http", "--oauth"], "--public-url"),
                         (["--http", "--oauth", "--public-url", "http://bridge.example.com"], "https"),
                         (["--http", "--oauth", "--public-url", URL + "/bridge"], "without a path"),
                         (["--http", "--oauth", "--public"], "--public-url"),
                         (["--http", "--oauth", "--public-url", URL, "--path-secret", "auto"], "takes the place of --path-secret"),
                         (["--http", "--oauth", "--public-url", URL, "--oauth-redirect", "http://chat.example/cb"], "https"),
                         (["--http", "--oauth-redirect", "https://chat.example/cb"], "goes with --oauth"),
                         (["--http", "--public-url", URL], "--oauth"),                                                      # the other key a reachable server may have
                         (["--http", "--public"], "--oauth")):
        with pytest.raises(SystemExit):
            cli.main(["serve", *refused])
        assert why in capsys.readouterr().err, refused
    assert calls == [], "nothing was served"
    assert cli.main(["serve", "--http", "--oauth", "--public-url", URL.upper() + "/", "--oauth-redirect", "https://chat.example/cb"]) == 0
    args, kw = calls[-1]
    assert args[3] is None and kw["oauth"] is True and kw["public_url"] == URL and kw["oauth_redirects"] == ("https://chat.example/cb",) and kw["allow_origins"] == []
    assert f"the connector URL is {URL}/mcp." in capsys.readouterr().err, "the address to enter in Claude is said at the start"
    assert cli.main(["serve", "--http", "--oauth", "--public-url", "http://127.0.0.1:8765"]) == 0, "http for a trial on this computer"
    assert cli.main(["serve", "--http"]) == 0 and "oauth" not in calls[-1][1], "without --oauth nothing changes"


def test_a_server_with_sign_in_is_served_without_uvicorns_request_lines(monkeypatch):
    served = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served.update(kw, app=app))
    monkeypatch.setattr(srv, "CONFINED", srv.CONFINED)          # run() sets it for the whole process
    srv.run("streamable-http", public_url=URL, oauth=True, oauth_redirects=("https://chat.example/cb",))
    assert served["access_log"] is False, "uvicorn's lines carry the query; signin.RequestLog writes the lines instead"
    assert srv.CONFINED is True and served["timeout_graceful_shutdown"] == 1
    with TestClient(served["app"], base_url=URL) as c:
        assert c.post("/mcp", json=INITIALIZE).status_code == 401
        assert c.get("/.well-known/oauth-authorization-server").json()["issuer"] == URL
        assert _register(c, redirect_uris=["https://chat.example/cb"]).status_code == 201
    for without in ({"public_url": None}, {"path_secret": "a-secret-in-the-url-as-well"}):
        with pytest.raises(ValueError, match="sign-in needs the public address"):
            srv.run("streamable-http", **{"public_url": URL, "oauth": True} | without)


def test_a_token_does_not_get_past_the_host_and_origin_checks(bridge):
    """--public-url keeps the SDK's checks on, and a signed-in client is held to them like any other."""
    b = bridge
    _, tokens, _ = _sign_in(b)
    bearer = {"accept": "application/json, text/event-stream", "authorization": f"Bearer {tokens['access_token']}"}
    assert b.c.post("/mcp", json=INITIALIZE, headers=bearer | {"host": "evil.example"}).status_code == 421
    assert b.c.post("/mcp", json=INITIALIZE, headers=bearer | {"origin": "https://evil.example"}).status_code == 403
    assert b.c.post("/mcp", json=INITIALIZE, headers=bearer | {"origin": "https://claude.ai"}).status_code == 200
    assert b.c.post("/mcp", json=INITIALIZE, headers=bearer | {"host": "127.0.0.1:8765"}).status_code == 200
