"""The server as a client starts it, on a software Field that plays in real time. Every message the Field gets is
written to a file at once, so that a test can read what it was left with when the server is gone.

    python -m tests.virtual_server FILE [stuck] [PORT, to serve over HTTP]"""
import sys
import time

from op_bridge import server as srv, session
from tests.virtual_field import VirtualField, connect, preset, shelve


class _Heard(list):
    """What the Field has got, in a file too: one message a line."""
    def __init__(self, path):
        super().__init__()
        self.file = open(path, "a", buffering=1)

    def append(self, heard):
        super().append(heard)
        self.file.write(f"{heard[1]}\n")

    def note(self, what: str) -> None:
        self.file.write(what + "\n")


class _Patch:
    setattr = staticmethod(setattr)


if __name__ == "__main__":
    kits = {f"drum {n}": preset("drum", f"kit {n}", start=[n] * 24) for n in range(1, 9)}
    field = VirtualField(slots={"synth 3": preset("fm", "big bottom"), **kits}, firmware="1.7.6", clock_bpm=120.0)
    field.log = _Heard(sys.argv[1])
    field.slow = 0.05               # the seconds a piece of a file takes, so that a visit has a middle
    field.on_file_mode = field.log.note
    shelve(session.HOME, preset("dimension", "glass"))
    connect(_Patch, srv, field, real_time=True)
    if "stuck" in sys.argv:             # a call into the system that never comes back, and takes no notice of anything
        field.recorder = lambda **kw: time.sleep(1000)
        srv.GRACE = 1.0
    port = next((int(a) for a in sys.argv[2:] if a.isdigit()), None)
    srv.end_well(stdio=port is None)
    srv.run("streamable-http" if port else "stdio", port=port or 0)
