"""Command line for humans: run the server, probe the device, set the mode and constraints."""
from __future__ import annotations

import argparse
import json
import secrets
import sys

from .session import HOME, MODES, Config, Constraints

LOOPBACK = ("127.0.0.1", "localhost", "::1")      # the addresses only this computer reaches, for which the MCP SDK checks the Host and Origin headers
MIN_SECRET = 16                                   # characters of a --path-secret typed by hand, when others can reach the server


def _constraint_value(key: str, text: str) -> object:
    """The value typed after key= as the type Constraints.clean expects; "none" or nothing lifts the limit."""
    if key.startswith("allow_"):
        return {"true": True, "yes": True, "on": True, "1": True, "false": False, "no": False, "off": False, "0": False}.get(text.lower(), text)
    if text.lower() in ("", "none"):
        default = Constraints()
        return getattr(default, key, None)
    if key in ("allowed_slots", "allowed_cc_params", "tempo_range", "extra_pitch_classes"):
        items = [x.strip() for x in text.split(",") if x.strip()]
        return [int(x) for x in items] if key == "extra_pitch_classes" else items
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="op-bridge", description="MCP bridge to a Teenage Engineering OP-1 field")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the MCP server")
    s.add_argument("--http", action="store_true", help="Streamable HTTP instead of stdio")
    s.add_argument("--host", default="127.0.0.1", help="address to listen on; any other than this computer's own (127.0.0.1, localhost, ::1) needs --path-secret or --oauth")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--path-secret", default=None, help="random path segment so the URL itself is the secret; 'auto' generates one")
    s.add_argument("--public-url", default=None, metavar="URL",
                   help="the address a tunnel such as cloudflared or ngrok gives the server, like https://field.example.com: only requests for that host, or "
                        "for this computer's own, are answered, and of those that name an Origin only the ones from that address, claude.ai, claude.com, "
                        "chatgpt.com, this computer and --allow-origin")
    s.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN",
                   help="with --public-url, one more Origin to answer, like https://app.example.com (the server names each Origin it refuses); may be given more than once")
    s.add_argument("--public", action="store_true", help="accept any Host and Origin header behind a tunnel; the fallback where --public-url cannot be used")
    s.add_argument("--oauth", action="store_true",
                   help="make every client sign in, in place of --path-secret: the browser asks for a one-time code that this terminal shows, and from then "
                        "on the client sends a token and the URL holds no secret. Needs --public-url with a hostname that stays (a named cloudflared tunnel, "
                        "an ngrok domain). Sign-ins live in memory: after a restart each client connects once more")
    s.add_argument("--oauth-redirect", action="append", default=[], metavar="URL",
                   help="with --oauth, a further address a sign-in may be sent back to, besides Claude's callback and a program on the browser's own computer; "
                        "the terminal names the address when a client is refused for it (repeatable)")
    s.add_argument("--confine-paths", action=argparse.BooleanOptionalAction, default=None,
                   help="let the tools that take a file path (author_sampler_preset, sample_from_take, listen_to_take, stream_to_tape, "
                        "speech_intelligibility) read only files under OP_BRIDGE_HOME, never any WAV on this computer; on by default with --http, off over stdio")

    st = sub.add_parser("status", help="show config and device presence")
    m = sub.add_parser("mode", help="set freeform or guided mode"); m.add_argument("mode", choices=MODES)
    c = sub.add_parser("constraints", help="set or clear constraints (human side; the model can only tighten)")
    c.add_argument("action", choices=["set", "clear", "show"]); c.add_argument("pairs", nargs="*", help="key=value, e.g. key='D minor' tempo=96 allow_master=false allowed_slots='synth 1,synth 2'; tempo=none lifts one limit")
    ch = sub.add_parser("channel", help="tell the bridge which MIDI channel the Field is set to (1-16)"); ch.add_argument("channel", type=int, choices=range(1, 17), metavar="1-16")
    p = sub.add_parser("probe", help="characterize the connected Field"); p.add_argument("args", nargs="*")
    sub.add_parser("sessions", help="list sessions")
    u = sub.add_parser("use", help="switch session"); u.add_argument("name")

    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from .server import end_well, public_address, run
        secret = secrets.token_urlsafe(18) if a.path_secret == "auto" else a.path_secret
        behind = a.public_url is not None               # also when it is empty, as an unset variable leaves it: that is an error, not a server without the checks
        if behind and a.public:
            ap.error("--public-url checks the Host and Origin headers and --public turns the checks off: use one of them")
        if a.allow_origin and not behind:
            ap.error("--allow-origin adds to what --public-url lets through, and needs it")
        if behind and not a.http:
            ap.error("--public-url is for a server that a tunnel reaches, and needs --http")
        try:
            address = public_address(a.public_url) if behind else None
            origins = [public_address(o) for o in a.allow_origin]
        except ValueError as e:
            ap.error(str(e))
        redirects: tuple[str, ...] = ()
        if a.oauth:
            from .signin import https_or_this_computer, return_address
            if not a.http:
                ap.error("--oauth goes with --http: over stdio the only client is the program that started the server")
            if secret:
                ap.error("--oauth takes the place of --path-secret: with sign-in the URL holds no secret")
            if not address:
                ap.error("--oauth needs --public-url https://your-tunnel-host: clients are told where to sign in when the server starts, "
                         "so the tunnel needs a hostname that stays (a named cloudflared tunnel, an ngrok domain)")
            try:
                https_or_this_computer(address)
                redirects = tuple(return_address(u) for u in a.oauth_redirect)
            except ValueError as e:
                ap.error(str(e))
        elif a.oauth_redirect:
            ap.error("--oauth-redirect goes with --oauth")
        exposed = a.http and (a.public or bool(address) or a.host not in LOOPBACK)          # reachable from beyond this computer
        if exposed and not secret and not a.oauth:
            ap.error(f"{'--public' if a.public else '--public-url' if address else '--host ' + a.host} needs --path-secret (use 'auto'), "
                     "or --oauth with --public-url: without one of them anyone who finds the URL, through the tunnel or on the network, can drive the Field")
        if exposed and secret and len(secret) < MIN_SECRET:
            ap.error(f"--path-secret is the only key to a server others can reach: use 'auto', or {MIN_SECRET} characters or more that nobody could guess")
        confined = a.http if a.confine_paths is None else a.confine_paths
        if a.http:
            url = f"http://{a.host}:{a.port}/{secret + '/' if secret else ''}mcp"
            print(f"op-bridge MCP server on {url}" + (" (file paths confined to OP_BRIDGE_HOME)" if confined else ""), file=sys.stderr)
            if a.oauth:
                print(f"clients sign in: the connector URL is {address}/mcp. When one connects, the code its sign-in page asks for appears here. "
                      f"Requests for any other host than {address.partition('://')[2]} or this computer are refused", file=sys.stderr)
            elif address:
                print(f"the connector URL is {address}/{secret}/mcp; requests for any other host than {address.partition('://')[2]} or this computer are refused", file=sys.stderr)
        end_well(stdio=not a.http)
        checked = {"public_url": address, "allow_origins": origins} if address else {}
        if a.oauth:
            checked |= {"oauth": True, "oauth_redirects": redirects}
        run("streamable-http" if a.http else "stdio", a.host, a.port, secret, a.public, confine=a.confine_paths, **checked)
        return 0
    try:
        cfg = Config.load(repair=a.cmd == "mode" or a.cmd == "constraints" and a.action == "clear")
    except ValueError as e:
        print(e, file=sys.stderr); return 2
    if a.cmd == "status":
        from .device import find_midi_output, find_audio_input
        print(json.dumps({"home": HOME, "mode": cfg.mode, "midi_channel": cfg.midi_channel, "session": cfg.current_session, "constraints": cfg.constraints.__dict__,
                          "field_midi": find_midi_output(), "field_audio": find_audio_input()}, indent=1))
        return 0
    if a.cmd == "mode":
        cfg.mode = a.mode; cfg.save(); print(f"mode: {a.mode}"); return 0
    if a.cmd == "channel":
        cfg.midi_channel = a.channel; cfg.save(); print(f"midi channel: {a.channel}"); return 0
    if a.cmd == "constraints":
        if a.action == "clear":
            cfg.constraints = Constraints(); cfg.save(); print("constraints cleared"); return 0
        if a.action == "set":
            for pair in a.pairs:
                k, _, v = pair.partition("=")
                try:
                    setattr(cfg.constraints, k, Constraints.clean(k, _constraint_value(k, v.strip())))
                except (ValueError, TypeError) as e:
                    print(f"{pair}: {e}; nothing was changed", file=sys.stderr); return 2
            try:
                cfg.constraints.check_together()
            except ValueError as e:
                print(f"{e}; nothing was changed", file=sys.stderr); return 2
            cfg.save()
        print(json.dumps(cfg.constraints.__dict__, indent=1)); return 0
    if a.cmd == "probe":
        from .probe import main as probe_main
        return probe_main(a.args)
    if a.cmd == "sessions":
        from .session import list_sessions
        print("\n".join(list_sessions()) or "(none)"); return 0
    if a.cmd == "use":
        cfg.current_session = a.name; cfg.save(); print(f"session: {a.name}"); return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
