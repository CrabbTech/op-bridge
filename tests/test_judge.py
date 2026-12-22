"""Who ranks sounds against a request in words: what the local rules read in it, and how Jev is asked, a few sounds at a time and
within a deadline, with the local rules in its place when it is slow or answers nonsense; and sound_search, which has its rolls
ranked this way. Jev is a small HTTP server on this machine, the Field is made of software."""
import contextlib
import http.server
import json
import os
import threading
import time

import pytest

from op_bridge import judge as JU, server as srv, session, sounds as SO
from op_bridge.jobs import Cancelled
from op_bridge.session import Config
from tests.virtual_field import VirtualField, connect


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    (d / "secrets.env").write_text("TYPESAFE_API_KEY=test-key-never-sent\n")
    return str(d)


@pytest.fixture
def jev(monkeypatch):
    """Jev's address on this machine. It answers after `delay` seconds, with the best score for a bass and a low one for anything
    else, or with whatever `reply` holds, and counts how many requests came and how many were there at once."""
    state = {"reply": None, "delay": 0.0, "calls": 0, "in_flight": 0, "peak": 0}
    counting = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            sound = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["state"]
            with counting:
                state["calls"] += 1
                state["in_flight"] += 1
                state["peak"] = max(state["peak"], state["in_flight"])
            time.sleep(state["delay"])
            with counting:
                state["in_flight"] -= 1
            reply = json.dumps({"answers": {"match": {"score": 4 if "bass" in sound["roles"] else 1, "confidence": 0.9}}}).encode() if state["reply"] is None else state["reply"]
            with contextlib.suppress(OSError):          # whoever asked did not wait this long
                self.send_response(200); self.end_headers(); self.wfile.write(reply)

        def log_message(self, *args):
            pass
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(JU, "JEV_URL", f"http://127.0.0.1:{httpd.server_port}/")
    yield state
    httpd.shutdown(); httpd.server_close()


def _sounds(n: int) -> list[dict]:
    """Made-up candidates: every second one a dark bass, the others bright leads."""
    return [{"engine": "dsynth", "name": f"sound {i}", "tags": ["dark" if i % 2 else "bright", "sustained"], "roles": ["bass" if i % 2 else "lead"]} for i in range(n)]


# --------------------------------------------------------------------------- the local rules

SOUNDS = {
    "murk": {"tags": ["dark", "sustained", "sub-heavy"], "roles": ["bass", "drone"], "descriptors": ["pure"]},
    "sheen": {"tags": ["bright", "instant attack", "decaying", "harmonic"], "roles": ["lead", "keys"], "descriptors": ["bell-like"]},
    "cloud": {"tags": ["slow attack", "sustained", "wide stereo", "moving"], "roles": ["pad"], "descriptors": ["warm", "detuned -45 cents"]},
    "hiss": {"tags": ["noisy", "very bright", "short"], "roles": ["fx"], "descriptors": ["breathy"]},
    "slab": {"tags": ["dark", "slow attack", "sustained", "static"], "roles": ["pad"], "descriptors": ["hollow"]},
    "felt": {"tags": ["warm", "instant attack", "decaying", "harmonic"], "roles": ["keys"], "descriptors": ["plucky"]},
}


@pytest.mark.parametrize("request_, best, not_first", [
    ("dark sustained bass", "murk", ()), ("not dark, bright lead", "sheen", ("murk",)), ("anything but dark", None, ("murk",)),
    ("a wide pad with a slow attack", "cloud", ()), ("pad without movement", "slab", ()), ("very bright and short", "hiss", ()),
    ("less bright keys", "felt", ()), ("not-so-bright keys", "felt", ()), ("keys - not bright - warm", "felt", ()), ("non-noisy lead", "sheen", ()),
    ("a not too dark pad", "cloud", ()), ("a wide, never dark pad", "cloud", ()), ("no-nonsense bass", "murk", ()), ("not too much bass", None, ("murk",)),
    ("not a pad", None, ("cloud", "slab")), ("keys, no bright lead", "felt", ()), ("without a dark pad or bass", None, ("murk", "cloud", "slab")),
    ("bright, no noise", "sheen", ("hiss",)), ("darker, with sub", "murk", ()), ("a bell", "sheen", ()), ("detuned", "cloud", ()),
    ("a subtle white texture", None, ("murk", "sheen")),
    ("less bright synth keys", "felt", ()), ("not too bright a pad", "cloud", ()), ("not that dark a pad", "cloud", ()), ("not like a pad", None, ("cloud", "slab")),
    ("not quite a pad", None, ("cloud", "slab")), ("not one of the pads", None, ("cloud", "slab")), ("not bass or a lead", None, ("murk", "sheen"))])
def test_the_local_rules_read_phrases_and_refusals(home, monkeypatch, request_, best, not_first):
    os.remove(os.path.join(home, "secrets.env"))
    out = JU.rank([{"engine": "dna", "name": name, **sound} for name, sound in SOUNDS.items()], request_, top=4)
    ranked = [sound["name"] for _, sound in out["ranked"]]
    assert out["judge"] == "local" and len(ranked) == 4 and (best is None or ranked[0] == best) and ranked[0] not in not_first, out["ranked"]


def test_a_refusal_takes_the_instrument_with_it_only_when_it_is_about_it():
    for request_, asks, refuses in (("less boomy kick", "kick", "boomy"), ("not too harsh synth lead", "synth lead", "too harsh"), ("not as bright a brass pad", "brass pad", "as bright a"),
                                    ("not bell like keys", "keys", "bell like"), ("not a dark choir", "choir", "a dark"), ("less noisy hi-hats", "hi-hats", "noisy"), ("not too dark or thin strings", "strings", "too dark or thin"),
                                    ("not kick drum", "", "kick drum"), ("less kick", "", "kick"), ("not like pads", "", "like pads"), ("not really a pad", "", "really a pad"),
                                    ("not so much a pad", "", "so much a pad"), ("not synth brass", "", "synth brass"), ("no harsh lead", "", "harsh lead")):
        assert (SO.split_request(request_)[0].strip(), SO.split_request(request_)[1]) == (asks, refuses), request_


# --------------------------------------------------------------------------- asking Jev

def test_answers_that_are_no_answers_leave_the_ranking_to_the_local_rules(home, jev):
    jev["reply"] = json.dumps({"answers": {"match": {"score": 3, "confidence": 0.8}}}).encode()
    out = JU.rank(_sounds(4), "dark sustained bass")
    assert out["judge"] == "jev" and [score for score, _ in out["ranked"]] == [0.75] * 4
    for nonsense in (b"", b"<html>busy</html>", b"[]", b"{}", b'{"answers": null}', b'{"answers": [1, 2]}', b'{"answers": {"match": "yes"}}', b'{"answers": {"match": {}}}',
                     b'{"answers": {"match": {"score": null}}}', b'{"answers": {"match": {"score": "high"}}}', b'{"answers": {"match": {"score": NaN}}}', b'{"answers": {"other": {"score": 4}}}'):
        jev["reply"] = nonsense
        out = JU.rank(_sounds(4), "dark sustained bass")
        assert out["judge"] == "local" and "Jev gave no answer" in out["fallback"] and out["ranked"][0][1]["roles"] == ["bass"], nonsense


def test_jev_is_asked_a_few_sounds_at_a_time_and_ranks_by_its_answers(home, jev):
    jev["delay"] = 0.3
    t0 = time.monotonic()
    out = JU.rank(_sounds(8), "dark sustained bass", top=4)
    elapsed = time.monotonic() - t0
    assert out["judge"] == "jev" and "fallback" not in out and [(score, sound["roles"]) for score, sound in out["ranked"]] == [(1.0, ["bass"])] * 4
    assert jev["calls"] == 8 and jev["peak"] == JU.JEV_WORKERS, "every sound was judged, four requests in flight at a time"
    assert elapsed < 8 * 0.3, f"{elapsed:.2f} s: the requests did not go out one after another"


def test_a_ranking_ends_at_its_deadline_and_falls_back_to_the_local_rules(home, jev):
    jev["delay"] = 3.0
    t0 = time.monotonic()
    out = JU.rank(_sounds(8), "dark sustained bass", deadline=t0 + 0.5)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5, f"{elapsed:.2f} s"
    assert out["judge"] == "local" and "local rules" in out["fallback"] and "Jev gave no answer" in out["fallback"]
    assert out["ranked"][0][1]["roles"] == ["bass"], "the local rules still rank the request"
    jev["delay"] = 0.6
    assert JU.rank(_sounds(4), "dark sustained bass")["judge"] == "jev", "whoever sets no deadline gets Jev's full time"


def test_a_long_ranking_says_how_far_it_is_and_can_be_cancelled(home, jev):
    said, cancel = [], threading.Event()
    assert JU.rank(_sounds(10), "dark sustained bass", cancel=cancel, progress=said.append)["judge"] == "jev"
    assert said == [f"waiting for Jev on sound {n} of 10" for n in range(1, 11)] and jev["calls"] == 10
    jev["delay"] = 0.05
    with pytest.raises(Cancelled):
        JU.rank(_sounds(40), "dark sustained bass", cancel=cancel, progress=lambda text: cancel.set() if "sound 3 of" in text else None)
    assert jev["calls"] < 10 + 40, "nobody asks about the sounds that were still waiting"


def test_the_estimate_follows_the_judge(home, monkeypatch):
    assert JU.expected_rank_seconds(0) == 0.0
    assert JU.expected_rank_seconds(5) == 2 * JU.JEV_TYPICAL_SECONDS + 0.5 and JU.expected_rank_seconds(4) == JU.JEV_TYPICAL_SECONDS + 0.5
    cfg = Config.load(); cfg.judge = "local"; cfg.save()
    assert JU.expected_rank_seconds(40) == 0.0, "the local rules take no time"
    cfg.judge = "auto"; cfg.save()
    os.remove(os.path.join(home, "secrets.env"))
    assert JU.expected_rank_seconds(40) == 0.0, "without a key there is no Jev"
    out = JU.rank(_sounds(3), "bright lead")
    assert out["judge"] == "local" and "fallback" not in out and out["ranked"][0][1]["roles"] == ["lead"]


# --------------------------------------------------------------------------- sound_search

def _job(job_id: str, until, limit: float = 20.0) -> dict:
    """A job's status once `until` holds for it."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        st = srv.job_status(job_id)
        if until(st):
            return st
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} after {limit} s: {st}")


def test_a_search_stays_inside_the_tool_call_and_only_a_job_waits_for_a_slow_jev(home, jev, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    monkeypatch.setattr(srv, "SYNC_LIMIT", 4.0)
    monkeypatch.setattr(JU, "JEV_TYPICAL_SECONDS", 0.1)     # Jev is expected to be quick, so one roll fits in the call ...
    jev["delay"] = 5.0                                       # ... and then is not
    t0 = time.monotonic()
    out = srv.sound_search(1, "dark sustained bass", iterations=1, seconds=0.1)
    elapsed = time.monotonic() - t0
    assert elapsed < srv.SYNC_LIMIT, f"{elapsed:.2f} s"
    assert out["judge"] == "local" and "Jev gave no answer" in out["fallback"] and out["best_roll"] == 1
    jev["delay"] = 0.2
    job = srv.sound_search(1, "dark sustained bass", iterations=6, seconds=0.1)
    done = _job(job["job_id"], lambda st: st["status"] != "running")
    assert job["kind"] == "sound_search" and done["status"] == "done" and done["result"]["judge"] == "jev" and len(done["result"]["rolls"]) == 6
    jev["delay"] = 0.5
    job = srv.sound_search(1, "dark sustained bass", iterations=6, seconds=0.1)
    _job(job["job_id"], lambda st: "Jev" in st["stage"])
    srv.cancel_job(job["job_id"])
    assert _job(job["job_id"], lambda st: st["status"] not in ("running", "cancelling"))["status"] == "cancelled"
