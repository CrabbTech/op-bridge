"""Command line for humans: run the server, probe the device, set the MIDI channel and the session."""
from __future__ import annotations

import argparse
import json
import sys

from .session import HOME, Config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="op-bridge", description="MCP bridge to a Teenage Engineering OP-1 field")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("serve", help="run the MCP server over stdio, for the client that starts it")

    st = sub.add_parser("status", help="show config and device presence")
    ch = sub.add_parser("channel", help="tell the bridge which MIDI channel the Field is set to (1-16)"); ch.add_argument("channel", type=int, choices=range(1, 17), metavar="1-16")
    p = sub.add_parser("probe", help="characterize the connected Field"); p.add_argument("args", nargs="*")
    sub.add_parser("sessions", help="list sessions")
    u = sub.add_parser("use", help="switch session"); u.add_argument("name")

    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from .server import end_well, run
        end_well()
        run()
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
