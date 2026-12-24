"""How the server ends, and how a call does that somebody stops: whatever the Field holds then is let go. Each test runs the
server as its client does, as a process of its own on a software Field that plays in real time."""
import contextlib
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time

import anyio
import pytest
from mcp import Client as OverHttp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LONG = {"tempo": 60, "send_clock": False, "tail_seconds": 0.3, "notes": [{"start": 0, "duration": 40, "pitch": p} for p in ("C3", "G3")]}


class Client:
    """A client that can do to its server what a real one does: end the connection, press stop, or kill it."""
    def __init__(self, home, *how):
        self.heard, self.asked = os.path.join(home, "heard.txt"), 0
        self.server = subprocess.Popen([sys.executable, "-m", "tests.virtual_server", self.heard, *how], cwd=ROOT, env={**os.environ, "OP_BRIDGE_HOME": home}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.answer(self.ask("initialize", protocolVersion="2025-06-18", capabilities={}, clientInfo={"name": "test", "version": "0"}))
        self.tell("notifications/initialized")

    def tell(self, method, **params):
        self.server.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"); self.server.stdin.flush()

    def ask(self, method, **params):
        self.asked += 1
        self.server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.asked, "method": method, "params": params}) + "\n"); self.server.stdin.flush()
        return self.asked

    def call(self, tool, **args):
        return self.ask("tools/call", name=tool, arguments=args)

    def answer(self, to):
        while (reply := json.loads(self.server.stdout.readline())).get("id") != to:
            pass
        return reply.get("result", reply)

    def field_got(self):
        return open(self.heard).read().split("\n")[:-1] if os.path.exists(self.heard) else []

    def until(self, what, seconds=20.0):
        """Wait until the Field has got something."""
        end = time.monotonic() + seconds
        while not any(re.search(what, m) for m in self.field_got()):
            assert time.monotonic() < end and self.server.poll() is None, f"the Field never got {what}: {self.field_got()[-5:]}"
            time.sleep(0.02)

    def close(self):
        if self.server.poll() is None:
            self.server.kill()
        self.server.wait()


@pytest.fixture
def client(tmp_path):
    c = Client(str(tmp_path))
    yield c
    c.close()


def _hanging(got):
    """The notes the Field still holds, and whether its tape still runs."""
    on, tape = set(), False
    for m in got:
        if note := re.match(r"note_(on|off) .*note=(\d+) velocity=(\d+)", m):
            (on.add if note[1] == "on" and note[3] != "0" else on.discard)(note[2])
        elif cc := re.match(r"control_change .*control=(104|105|107) ", m):
            tape = cc[1] != "104"
    return sorted(on), tape


# --------------------------------------------------------------------------- the server ends

WAYS = {"the client goes away": lambda s: s.stdin.close(), "the server is ended": lambda s: s.send_signal(signal.SIGTERM), "the terminal is closed": lambda s: s.send_signal(signal.SIGHUP)}
WORK = {
    "a take in the background": ("play", dict(score=LONG, wait=False), "note_on .*note=55"),
    "a take somebody waits for": ("play", dict(score=LONG, wait=True), "note_on .*note=55"),
    "one long note": ("audition", dict(pitches=["C3"], seconds=20), "note_on"),
    "the tape while it is copied": ("backup_tape", dict(seconds=60), "control=105"),
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("work", WORK)
def test_a_server_that_ends_lets_go_of_the_field(client, work, way):
    """Nobody is there any more to end a note or a recording. A client waits a few seconds, and then it kills its server."""
    tool, args, sign = WORK[work]
    client.call(tool, **args)
    client.until(sign)
    begin = time.monotonic()
    WAYS[way](client.server)
    client.server.wait(timeout=10)
    assert _hanging(client.field_got()) == ([], False), client.field_got()[-6:]
    assert time.monotonic() - begin < 4.0


@pytest.mark.parametrize("way", WAYS)
def test_a_server_that_ends_during_a_visit_brings_the_field_back(client, way):
    client.call("soundcheck", slots=["drum"], hear=False, wait=False)
    client.until("file mode")
    time.sleep(0.3)
    WAYS[way](client.server)
    client.server.wait(timeout=10)
    got = client.field_got()
    assert got[-1] == "normal mode" and got.count("file mode") == got.count("normal mode"), got[-4:]


def test_a_server_that_was_started_to_outlive_its_terminal_does():
    """As nohup starts it."""
    code = "import signal, time; signal.signal(signal.SIGHUP, signal.SIG_IGN); from op_bridge import server; server.end_well(stdio=False); print('ready', flush=True); time.sleep(30)"
    server = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert server.stdout.readline() == "ready\n"
        server.send_signal(signal.SIGHUP)
        with pytest.raises(subprocess.TimeoutExpired):
            server.wait(timeout=1.0)
        server.send_signal(signal.SIGTERM)
        assert server.wait(timeout=5.0) == -signal.SIGTERM
    finally:
        server.kill()


def test_a_server_that_is_stuck_does_not_outlive_its_client(tmp_path):
    """One that lives on unseen holds the Field, and every other server finds it busy."""
    c = Client(str(tmp_path), "stuck")
    try:
        c.call("audition", pitches=["C3"])
        time.sleep(1.0)
        c.server.stdin.close()
        c.server.wait(timeout=10)
    finally:
        c.close()
    with open(tmp_path / ".device.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.anyio
async def test_a_server_over_http_does_not_wait_for_a_take_to_end(tmp_path):
    """There the client is somewhere else, and whoever serves presses Ctrl-C."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    heard = tmp_path / "heard.txt"
    server = subprocess.Popen([sys.executable, "-m", "tests.virtual_server", str(heard), str(port)], cwd=ROOT, env={**os.environ, "OP_BRIDGE_HOME": str(tmp_path)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with anyio.fail_after(20):
            while True:
                try:
                    await (await anyio.connect_tcp("127.0.0.1", port)).aclose()
                    break
                except OSError:
                    await anyio.sleep(0.1)

        async def play():
            with contextlib.suppress(BaseException):            # the line goes dead in the middle of its answer
                async with OverHttp(f"http://127.0.0.1:{port}/mcp") as c:
                    await c.call_tool("play", {"score": LONG, "wait": True})
        async with anyio.create_task_group() as calls:
            calls.start_soon(play)
            with anyio.fail_after(20):
                while not heard.exists() or "note_on" not in heard.read_text():
                    await anyio.sleep(0.05)
            server.send_signal(signal.SIGINT)
            await anyio.to_thread.run_sync(lambda: server.wait(timeout=10))
            calls.cancel_scope.cancel()
        assert _hanging(heard.read_text().split("\n")) == ([], False)
    finally:
        server.kill()


def test_a_recording_ends_with_the_server(client):
    client.call("record_to_tape", score=LONG, wait=False)
    client.until("control=107")
    client.until("note_on .*note=55")
    client.server.stdin.close()
    client.server.wait(timeout=10)
    assert _hanging(client.field_got()) == ([], False)


# --------------------------------------------------------------------------- somebody presses stop

def test_a_call_that_is_stopped_stops_playing(client):
    """What a call plays while the client waits is no job, so there is nothing else to stop it by."""
    playing = client.call("play", score=LONG, wait=True)
    client.until("note_on .*note=55")
    client.tell("notifications/cancelled", requestId=playing)
    client.until("note_off .*note=55", 2.0)
    assert _hanging(client.field_got()) == ([], False)
    assert not client.answer(client.call("audition", pitches=["C4"], seconds=0.2)).get("isError"), "the Field is free again"


def test_a_call_that_is_stopped_leaves_another_one_playing(client):
    """The second waits for the Field, and is told what holds it, by looking at the first."""
    client.call("play", score=LONG, wait=True)
    client.until("note_on .*note=55")
    waiting = client.call("audition", pitches=["C4"])
    time.sleep(0.5)
    client.tell("notifications/cancelled", requestId=waiting)
    time.sleep(3.5)
    assert _hanging(client.field_got())[0] == ["48", "55"], "it was the other one that somebody had stopped"


@pytest.mark.parametrize("wait", [True, False])
def test_panic_stops_what_plays(client, wait):
    client.call("play", score=LONG, wait=wait)
    client.until("note_on .*note=55")
    reply = client.answer(client.call("panic"))
    assert not reply.get("isError") and "stopped play" in reply["content"][0]["text"], reply
    assert _hanging(client.field_got()) == ([], False) and "control=123" in "".join(client.field_got())
    before = len(client.field_got())
    time.sleep(0.5)
    assert len(client.field_got()) == before, "and nothing goes on playing"
