"""Command line for humans: run the server, probe the device, set the MIDI channel and the session."""
from __future__ import annotations

import argparse
import json
import secrets
import sys

from .session import HOME, Config

LOOPBACK = ("127.0.0.1", "localhost", "::1")      # the addresses only this computer reaches, for which the MCP SDK checks the Host and Origin headers
MIN_SECRET = 16                                   # characters of a --path-secret typed by hand, when others can reach the server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="op-bridge", description="MCP bridge to a Teenage Engineering OP-1 field")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the MCP server")
    s.add_argument("--http", action="store_true", help="Streamable HTTP instead of stdio")
    s.add_argument("--host", default="127.0.0.1", help="address to listen on; any other than this computer's own (127.0.0.1, localhost, ::1) needs --path-secret")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--path-secret", default=None, help="random path segment so the URL itself is the secret; 'auto' generates one")
    s.add_argument("--public", action="store_true", help="accept any Host header (needed behind a tunnel such as cloudflared or ngrok)")
    s.add_argument("--confine-paths", action=argparse.BooleanOptionalAction, default=None,
                   help="let the tools that take a file path (author_sampler_preset, sample_from_take, listen_to_take, stream_to_tape, "
                        "speech_intelligibility) read only files under OP_BRIDGE_HOME, never any WAV on this computer; on by default with --http, off over stdio")

    st = sub.add_parser("status", help="show config and device presence")
    ch = sub.add_parser("channel", help="tell the bridge which MIDI channel the Field is set to (1-16)"); ch.add_argument("channel", type=int, choices=range(1, 17), metavar="1-16")
    p = sub.add_parser("probe", help="characterize the connected Field"); p.add_argument("args", nargs="*")
    sub.add_parser("sessions", help="list sessions")
    u = sub.add_parser("use", help="switch session"); u.add_argument("name")

    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from .server import end_well, run
        secret = secrets.token_urlsafe(18) if a.path_secret == "auto" else a.path_secret
        exposed = a.http and (a.public or a.host not in LOOPBACK)          # reachable from beyond this computer
        if exposed and not secret:
            ap.error(f"{'--public' if a.public else '--host ' + a.host} needs --path-secret (use 'auto'): without it anyone who finds the "
                     "URL, through the tunnel or on the network, can drive the Field")
        if exposed and len(secret) < MIN_SECRET:
            ap.error(f"--path-secret is the only key to a server others can reach: use 'auto', or {MIN_SECRET} characters or more that nobody could guess")
        confined = a.http if a.confine_paths is None else a.confine_paths
        if a.http:
            url = f"http://{a.host}:{a.port}/{secret + '/' if secret else ''}mcp"
            print(f"op-bridge MCP server on {url}" + (" (file paths confined to OP_BRIDGE_HOME)" if confined else ""), file=sys.stderr)
        end_well(stdio=not a.http)
        run("streamable-http" if a.http else "stdio", a.host, a.port, secret, a.public, confine=a.confine_paths)
        return 0
    try:
        cfg = Config.load(repair=a.cmd == "channel")
    except ValueError as e:
        print(e, file=sys.stderr); return 2
    if a.cmd == "status":
        from .device import find_midi_output, find_audio_input
        print(json.dumps({"home": HOME, "midi_channel": cfg.midi_channel, "session": cfg.current_session,
                          "field_midi": find_midi_output(), "field_audio": find_audio_input()}, indent=1))
        return 0
    if a.cmd == "channel":
        cfg.midi_channel = a.channel; cfg.save(); print(f"midi channel: {a.channel}"); return 0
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
