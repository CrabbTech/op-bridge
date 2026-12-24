"""Sign-in for a server others can reach: `serve --http --oauth --public-url https://your-tunnel-host`.

The bridge is its own OAuth authorization server, on the routes the MCP SDK ships (metadata, /register, /authorize,
/token, /revoke). What the SDK leaves open is who may sign in, and that is answered here without accounts or passwords:
whoever can read this server's terminal. A client that connects sends the browser to /signin, the terminal shows a
one-time code for that request, and the code typed into the page is the sign-in. From then on the client sends a
token in the Authorization header, and the URL holds no secret.

Everything is kept in memory, so a restart signs every client out and each connects once more.

What is guarded, and how:
- the one-time code: 8 characters of 31, good for one request, 5 minutes and 5 tries; 10 wrong codes in 10 minutes
  pause every sign-in, so guessing gets nowhere however many requests are opened
- where a sign-in may be sent back to: Claude's callback, a program on the computer of the browser (loopback), and
  what --oauth-redirect names; a client that names another address is not registered at all
- the tokens: random, bound to this server's URL (RFC 8707), an hour for an access token, a refresh token that is
  replaced with every use, and a whole sign-in is ended when a replaced refresh token (after half a minute's grace for
  requests that cross) or a used authorization code comes back
- the logs: a line for each request names its method, path and status and never its query or headers; of the one-time
  codes, the authorization codes and the tokens only a SHA-256 is kept, so nothing that is printed or dumped holds one
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import html
import secrets
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from mcp.server.auth.handlers.metadata import MetadataHandler
from mcp.server.auth.provider import (AccessToken, AuthorizationCode, AuthorizationParams, AuthorizeError, ProviderTokenVerifier, RefreshToken,
                                      RegistrationError, TokenError, construct_redirect_uri)
from mcp.server.auth.routes import build_metadata, cors_middleware
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions
from mcp.server.transport_security import RequestBodyLimitMiddleware
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import AnyUrl, ValidationError
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Route, request_response

# Where the hosted Claude apps (claude.ai, Desktop, mobile, Cowork) take a sign-in back, by Anthropic's connector
# authentication guide. The claude.com twin is not in that guide: it is here because Anthropic has said the callback
# may move to that domain of theirs.
CLAUDE_CALLBACKS = ("https://claude.ai/api/mcp/auth_callback", "https://claude.com/api/mcp/auth_callback")
LOOPBACK = ("localhost", "127.0.0.1", "::1")   # a native client such as Claude Code listens there, on a port of the moment (RFC 8252)

CODE_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"    # no 0 and O, no 1, I and L: it is read off a terminal and typed
CODE_LENGTH = 8                 # 31^8 is about 8.5e11
REQUEST_S = 300                 # a sign-in request and its one-time code
TRIES = 5                       # wrong codes one request takes
WAITING = 8                     # requests that wait at once; each puts a line on the terminal
WRONG = 10                      # wrong codes, over all requests, ...
WRONG_S = 600                   # ... within this time pause every sign-in until the oldest is that old
GRANT_CODE_S = 120              # the authorization code the client swaps for tokens
ACCESS_S = 3600
REFRESH_S = 30 * 86400          # from its last use
AGAIN_S = 30                    # a refresh token that was just replaced is taken once more: two requests of one client that cross
CLIENTS = 50                    # registered at once; Claude registers anew with every fresh connection
CLIENT_BYTES = 4096             # of one registration
SUBJECT = "owner"               # there is one resource owner: whoever reads the terminal


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def plain(text: object, most: int = 80) -> str:
    """What a stranger sent, fit for a terminal: printable ASCII only (a path arrives percent-decoded, so it could carry
    escape sequences that rewrite the screen) and no longer than `most`."""
    s = "".join(c if 32 <= ord(c) < 127 else "?" for c in str(text))
    return s if len(s) <= most else s[:most - 3] + "..."


def _typed(code: str) -> str:
    return "".join(c for c in code.upper() if c.isalnum())


def https_or_this_computer(address: str) -> str:
    """The --public-url (as server.public_address spells it) when clients sign in at it: HTTPS, unless it is this computer,
    because the one-time code and the tokens travel to it. Raises ValueError otherwise."""
    u = urlsplit(address)
    if u.scheme != "https" and u.hostname not in LOOPBACK:
        raise ValueError(f"--oauth needs an https --public-url, not {address}: the sign-in code and the tokens travel to it")
    return address


def return_address(url: str) -> str:
    """An --oauth-redirect as it is compared: a whole https URL, or http for this computer. Raises ValueError otherwise."""
    try:
        u = AnyUrl(url.strip())
    except ValidationError:
        raise ValueError(f"--oauth-redirect {url!r} is not a URL") from None
    if u.fragment or u.username or u.password or not (u.scheme == "https" or u.scheme == "http" and (u.host or "").strip("[]") in LOOPBACK):
        raise ValueError(f"--oauth-redirect {url!r} must be an https address, without a fragment or a user name")
    return str(u)


@dataclass
class _Waiting:
    """A sign-in request the browser has been sent to /signin for."""
    number: int
    client_id: str
    params: AuthorizationParams
    code_sha: str
    expires_at: float
    tries: int = TRIES


@dataclass
class _Token:
    """What is kept of an access or refresh token; the token itself is its key, as a hash."""
    client_id: str
    scopes: list[str]
    expires_at: float
    grant: str                  # the sign-in it descends from
    replaced_at: float = 0.0    # of a refresh token that has been used


class _Client(OAuthClientInformationFull):
    def validate_scope(self, requested_scope: str | None) -> list[str] | None:
        """This server has no scopes: a token opens all of it or nothing. A client that asks for some, as a habit or for a
        refresh token (offline_access), is not turned away for it; it gets a token without any."""
        return None


class _Code(AuthorizationCode):
    grant: str


class _Access(AccessToken):
    grant: str


class _Refresh(RefreshToken):
    grant: str


@dataclass
class SignIn:
    """The authorization server's state and the SDK's provider protocol over it. `public_url` is the address clients reach
    the server at, as server.public_address spells it. `say` puts a line on the terminal and `clock` tells the time; tests
    bring their own."""
    public_url: str
    mcp_path: str = "/mcp"
    redirects: tuple[str, ...] = ()                     # --oauth-redirect: further addresses a sign-in may be sent back to
    say: Callable[[str], None] = lambda line: print(line, file=sys.stderr, flush=True)
    clock: Callable[[], float] = time.time
    clients: dict[str, OAuthClientInformationFull] = field(default_factory=dict)
    waiting: dict[str, _Waiting] = field(default_factory=dict)
    codes: dict[str, _Code] = field(default_factory=dict)
    used_codes: dict[str, tuple[str, float]] = field(default_factory=dict)      # hash -> (grant, until)
    access: dict[str, _Token] = field(default_factory=dict)
    refresh: dict[str, _Token] = field(default_factory=dict)
    spent: dict[str, _Token] = field(default_factory=dict)                      # refresh tokens that were replaced
    wrong: deque[float] = field(default_factory=deque)
    asked: int = 0

    def __post_init__(self) -> None:
        self.settings = AuthSettings(issuer_url=https_or_this_computer(self.public_url), resource_server_url=self.public_url + self.mcp_path,
                                     client_registration_options=ClientRegistrationOptions(enabled=True), revocation_options=RevocationOptions(enabled=True),
                                     validate_token_resource=True)
        # as the metadata spells them: a client compares `iss` and `resource` with those, character by character
        self.issuer = str(self.settings.issuer_url)
        self.resource = str(self.settings.resource_server_url)
        self._allowed = {return_address(u) for u in (*CLAUDE_CALLBACKS, *self.redirects)}

    # ---- what the HTTP app is made of

    def verifier(self) -> ProviderTokenVerifier:
        return ProviderTokenVerifier(self)

    def routes(self) -> list[Route]:
        return [Route("/signin", endpoint=RequestBodyLimitMiddleware(request_response(self.page), 4096), methods=["GET", "POST"])]

    def metadata_route(self) -> Route:
        """The authorization server's metadata as the SDK builds it, plus two things that are true of this server and that
        the SDK does not say: every answer to an authorization request names the issuer (RFC 9207, which the MCP
        specification asks clients to check), and a client may be public, with no secret. It goes before the SDK's route."""
        o = self.settings
        md = build_metadata(o.issuer_url, None, o.client_registration_options, o.revocation_options)
        md.authorization_response_iss_parameter_supported = True
        md.token_endpoint_auth_methods_supported = ["none", "client_secret_post", "client_secret_basic"]
        return Route("/.well-known/oauth-authorization-server", endpoint=cors_middleware(MetadataHandler(md).handle, ["GET", "OPTIONS"]), methods=["GET", "OPTIONS"])

    # ---- housekeeping

    def _sweep(self) -> None:
        now = self.clock()
        for store in (self.waiting, self.codes, self.access, self.refresh, self.spent):
            for k in [k for k, v in store.items() if v.expires_at < now]:
                del store[k]
        for k in [k for k, (_, until) in self.used_codes.items() if until < now]:
            del self.used_codes[k]
        while self.wrong and self.wrong[0] < now - WRONG_S:
            self.wrong.popleft()

    def _paused_for(self) -> float:
        """Seconds until a code is taken again, 0 when one is taken now."""
        self._sweep()
        return self.wrong[0] + WRONG_S - self.clock() if len(self.wrong) >= WRONG else 0.0

    def _end(self, grant: str) -> None:
        """End a sign-in: every token that descends from it."""
        for store in (self.access, self.refresh, self.spent):
            for k in [k for k, v in store.items() if v.grant == grant]:
                del store[k]

    def _in_use(self, client_id: str) -> bool:
        return any(v.client_id == client_id for store in (self.waiting, self.codes, self.access, self.refresh) for v in store.values())

    def _may_return_to(self, uri: AnyUrl) -> bool:
        """Read as the browser will read it (pydantic parses a URL by the same rules), and it is this reading the browser is
        later sent to: no second parser sees a different host in the same string."""
        if uri.fragment or uri.username or uri.password:
            return False
        return str(uri) in self._allowed or uri.scheme == "http" and (uri.host or "").strip("[]") in LOOPBACK

    def _issue(self, client_id: str, scopes: list[str], grant: str) -> OAuthToken:
        now = self.clock()
        access, refresh = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.access[_sha(access)] = _Token(client_id, scopes, now + ACCESS_S, grant)
        self.refresh[_sha(refresh)] = _Token(client_id, scopes, now + REFRESH_S, grant)
        return OAuthToken(access_token=access, expires_in=ACCESS_S, refresh_token=refresh, scope=" ".join(scopes) or None)

    # ---- the SDK's provider protocol

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        return self.clients.get(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        """Anyone who reaches the server may register, so a registration is worth nothing by itself. It is refused when it
        names an address to return to that is not Claude's, a loopback one or one named on the command line: then even a
        code typed into the wrong page sends nothing to a stranger's site."""
        uris = client_info.redirect_uris or []
        if not uris or (elsewhere := [u for u in uris if not self._may_return_to(u)]):
            if uris:
                self.say(f"sign-in: refused to register a client that returns to {plain(elsewhere[0], 120)}. If it is yours, start with --oauth-redirect and that address.")
            raise RegistrationError("invalid_redirect_uri", "redirect_uris must be Claude's callback, a loopback address, or an address this server was started with")
        if len(client_info.model_dump_json()) > CLIENT_BYTES:
            raise RegistrationError("invalid_client_metadata", f"client metadata is over {CLIENT_BYTES} bytes")
        self._sweep()
        if len(self.clients) >= CLIENTS:
            idle = next((c for c in self.clients if not self._in_use(c)), None)     # the oldest that nothing depends on
            if idle is None:
                raise RegistrationError("invalid_client_metadata", "too many clients are registered")
            del self.clients[idle]
        self.clients[client_info.client_id] = _Client.model_validate(client_info.model_dump())

    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        """The SDK has checked the client, its redirect address and the PKCE challenge. The request now waits for the code,
        which goes to the terminal and nowhere else, and the browser goes to the page that asks for it."""
        if params.resource is not None and not self._is_this_server(params.resource):
            raise AuthorizeError("invalid_target", "this authorization server issues tokens for its own MCP server only")
        self._sweep()
        if len(self.waiting) >= WAITING:
            raise AuthorizeError("temporarily_unavailable", "too many sign-in requests are waiting; try again in a few minutes")
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
        self.asked += 1
        request = secrets.token_urlsafe(24)
        self.waiting[request] = _Waiting(self.asked, client.client_id, params, _sha(code), self.clock() + REQUEST_S)
        # the code comes first: the name behind it is the client's own word, and may say anything
        self.say(f"sign-in request {self.asked}: code {code[:4]}-{code[4:]} for the browser page that just opened (good for {REQUEST_S // 60} minutes; "
                 f"ignore it if you are not connecting right now). Asked by {self._who(client, params)}")
        return f"{self.issuer}/signin?request={request}"

    def _is_this_server(self, resource: str) -> bool:
        try:
            return str(AnyUrl(resource)).removesuffix("/") == self.resource.removesuffix("/")
        except ValidationError:
            return False

    async def load_authorization_code(self, client: OAuthClientInformationFull, authorization_code: str) -> _Code | None:
        self._sweep()
        key = _sha(authorization_code)
        if key in self.used_codes:              # a code that comes back was copied on its way: what it bought is taken away
            self._end(self.used_codes[key][0])
            self.say("sign-in: an authorization code was presented twice; the sign-in it belonged to has been ended")
            return None
        return c.model_copy(update={"code": authorization_code}) if (c := self.codes.get(key)) else None

    async def exchange_authorization_code(self, client: OAuthClientInformationFull, authorization_code: _Code) -> OAuthToken:
        key = _sha(authorization_code.code)
        if self.codes.pop(key, None) is None:
            raise TokenError("invalid_grant", "authorization code does not exist")
        self.used_codes[key] = (authorization_code.grant, authorization_code.expires_at)
        return self._issue(client.client_id, authorization_code.scopes, authorization_code.grant)

    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> _Refresh | None:
        self._sweep()
        key = _sha(refresh_token)
        if (t := self.spent.get(key)) and self.clock() - t.replaced_at > AGAIN_S:
            # the client and a thief cannot be told apart, so neither keeps the sign-in (OAuth 2.1, 4.3.1)
            self._end(t.grant)
            self.say("sign-in: a refresh token that had been replaced was presented again; that sign-in has been ended and its client has to connect once more")
            return None
        if (t := t or self.refresh.get(key)) is None:
            return None
        return _Refresh(token=refresh_token, client_id=t.client_id, scopes=t.scopes, expires_at=int(t.expires_at), resource=self.resource, subject=SUBJECT, grant=t.grant)

    async def exchange_refresh_token(self, client: OAuthClientInformationFull, refresh_token: _Refresh, scopes: list[str]) -> OAuthToken:
        """A new access token and a new refresh token for the old one, which from now on is spent. The access token that was
        issued with it runs its hour out: requests that carry it may be under way."""
        key = _sha(refresh_token.token)
        if (old := self.refresh.pop(key, None)) is not None:
            old.replaced_at = self.clock()
            self.spent[key] = old
        elif (old := self.spent.get(key)) is None or self.clock() - old.replaced_at > AGAIN_S:
            raise TokenError("invalid_grant", "refresh token does not exist")
        return self._issue(client.client_id, scopes, old.grant)

    async def load_access_token(self, token: str) -> _Access | None:
        if (t := self.access.get(_sha(token))) is None or t.expires_at < self.clock():
            return None
        return _Access(token=token, client_id=t.client_id, scopes=t.scopes, expires_at=int(t.expires_at), resource=self.resource, subject=SUBJECT, grant=t.grant)

    async def revoke_token(self, token: _Access | _Refresh) -> None:
        self._end(token.grant)

    async def exchange_identity_assertion(self, client: OAuthClientInformationFull, params: object) -> OAuthToken:
        raise TokenError("unsupported_grant_type", "The JWT bearer grant is not supported by this authorization server")

    # ---- the page that asks for the code

    def _who(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        return f"{plain(client.client_name or 'a client without a name', 40)!r}, which returns to {plain(params.redirect_uri.host, 60)}"

    def _back(self, w: _Waiting, **answer: str | None) -> RedirectResponse:
        """Send the browser back to the client with the answer, the client's own state, and who answered (RFC 9207)."""
        url = construct_redirect_uri(str(w.params.redirect_uri), **answer, state=w.params.state, iss=self.issuer)
        return RedirectResponse(url, status_code=302, headers=_HEADERS)

    async def page(self, request: Request) -> Response:
        """GET shows the form for a waiting request. POST takes the code: the right one sends the browser back to the client
        with an authorization code, a wrong one costs a try. There is no cookie and no session, so a request forged from
        another site has nothing to ride on: it would need the code like anyone else."""
        form = await request.form() if request.method == "POST" else request.query_params
        rid, typed = str(form.get("request", "")), str(form.get("code", ""))
        self._sweep()
        if (w := self.waiting.get(rid)) is None:
            return _html(410, "This sign-in request is no longer open", "<p>It was answered, or its five minutes are over. Go back to the app and connect again.</p>")
        client = self.clients.get(w.client_id)
        if request.method == "POST" and form.get("cancel") is not None:
            del self.waiting[rid]
            self.say(f"sign-in request {w.number}: cancelled in the browser")
            return self._back(w, error="access_denied", error_description="the sign-in was cancelled")
        note, status = "", 200
        if request.method == "POST" and _typed(typed):
            if (pause := self._paused_for()) > 0:
                note, status = f"Too many wrong codes were entered. Sign-in is paused for {int(pause // 60) + 1} more minutes.", 429
            elif hmac.compare_digest(_sha(_typed(typed)), w.code_sha):
                del self.waiting[rid]
                code = secrets.token_urlsafe(32)        # 256 bits; kept, like every secret here, as its hash only
                self.codes[_sha(code)] = _Code(code="", scopes=w.params.scopes or [], expires_at=self.clock() + GRANT_CODE_S, client_id=w.client_id,
                                               code_challenge=w.params.code_challenge, redirect_uri=w.params.redirect_uri,
                                               redirect_uri_provided_explicitly=w.params.redirect_uri_provided_explicitly, resource=self.resource,
                                               subject=SUBJECT, grant=secrets.token_urlsafe(12))
                self.say(f"sign-in request {w.number}: code accepted, the client is signed in")
                return self._back(w, code=code)
            else:
                w.tries -= 1
                self.wrong.append(self.clock())
                if len(self.wrong) == WRONG:
                    self.say(f"sign-in: {WRONG} wrong codes within {WRONG_S // 60} minutes. Every sign-in is paused until the oldest of them is that old; "
                             "clients that are signed in go on working")
                if w.tries <= 0:
                    del self.waiting[rid]
                    self.say(f"sign-in request {w.number}: {TRIES} wrong codes, the request is closed")
                    return self._back(w, error="access_denied", error_description="too many wrong codes")
                self.say(f"sign-in request {w.number}: a wrong code was entered ({w.tries} tries left)")
                note, status = f"That is not the code for request {w.number}. {w.tries} {'tries' if w.tries > 1 else 'try'} left.", 401
        host = w.params.redirect_uri.host or ""
        local = host.strip("[]") in LOOPBACK
        where = (f"a program on this computer (<b>{html.escape(host)}</b>)" if local else f"<b>{html.escape(host)}</b>")
        body = (f"<p>An app that calls itself <b>{html.escape(plain(client.client_name if client and client.client_name else 'unnamed', 60))}</b> asks to use the "
                f"OP-1 field bridge: play the Field, change its sounds and read the session files. After sign-in this browser goes back to {where}.</p>"
                + ("<p class=warn>Any program on this computer can ask this way and take any name. Go on only if you started connecting just now.</p>" if local else "")
                + (f"<p class=warn role=alert>{html.escape(note)}</p>" if note else "")
                + f"<form method=post action=/signin><input type=hidden name=request value=\"{html.escape(rid, quote=True)}\">"
                  f"<label for=code>Code for <b>request {w.number}</b>, shown in the terminal where op-bridge runs</label>"
                  "<input id=code name=code autofocus autocomplete=off autocapitalize=characters spellcheck=false maxlength=24 placeholder=XXXX-XXXX>"
                  "<div><button type=submit>Sign in</button> <button type=submit name=cancel value=1 class=quiet>Cancel</button></div></form>"
                  "<p class=small>If you did not start this, close the page: without the code nothing is granted.</p>")
        return _html(status, "Sign in to the OP-1 field bridge", body)


_STYLE = ("body{font:16px/1.5 system-ui,sans-serif;max-width:34rem;margin:10vh auto;padding:0 1.2rem;color:#1f2328;background:#fff}"
          "h1{font-size:1.3rem}label{display:block;margin:1.2rem 0 .4rem}"
          "input[name=code]{font:1.4rem ui-monospace,monospace;letter-spacing:.12em;padding:.5rem .7rem;width:14ch;text-transform:uppercase;border:1px solid #8c959f;border-radius:6px}"
          "button{font:inherit;margin-top:1rem;padding:.5rem 1.1rem;border-radius:6px;border:1px solid #1f2328;background:#1f2328;color:#fff;cursor:pointer}"
          "button.quiet{background:#fff;color:#1f2328}.warn{background:#fff8c5;border:1px solid #d4a72c;border-radius:6px;padding:.6rem .8rem}.small{color:#57606a;font-size:.875rem}"
          "@media(prefers-color-scheme:dark){body{background:#0d1117;color:#e6edf3}button{background:#e6edf3;color:#0d1117;border-color:#e6edf3}"
          "button.quiet{background:#0d1117;color:#e6edf3}.warn{background:#3a2d00;border-color:#9e6a03}.small{color:#9198a1}input[name=code]{background:#0d1117;color:#e6edf3}}")
# The page runs no script and loads nothing, may not be framed (so no other site can lay itself over the form), is kept by
# no cache, and passes its address, which names the request, to no site it leads to.
_HEADERS = {"Cache-Control": "no-store", "Pragma": "no-cache", "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": f"default-src 'none'; style-src 'sha256-{base64.b64encode(hashlib.sha256(_STYLE.encode()).digest()).decode()}'; "
                                       "frame-ancestors 'none'; base-uri 'none'"}


def _html(status: int, title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content=\"width=device-width,initial-scale=1\">"
                        f"<meta name=robots content=noindex><title>{html.escape(title)}</title><style>{_STYLE}</style><h1>{html.escape(title)}</h1>{body}</html>",
                        status_code=status, headers=_HEADERS)


class RequestLog:
    """A line on the terminal for each HTTP request: method, path and status. Never the query (an authorization request
    carries the client's state there, and the page's address names the sign-in request) and never a header (a token)."""

    def __init__(self, app, say: Callable[[str], None] | None = None) -> None:
        self.app, self.say = app, say or (lambda line: print(line, file=sys.stderr, flush=True))

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        status = []

        async def sending(message) -> None:
            if message["type"] == "http.response.start":
                status.append(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, sending)
        finally:
            self.say(f"{time.strftime('%H:%M:%S')} {plain(scope.get('method', '?'), 10)} {plain(scope.get('path', '?'))} {status[0] if status else 'no answer'}")
