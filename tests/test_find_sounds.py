"""find_sounds and the Jev judge without the network: match requests go out a few at a time, a tool call stays inside
the sync limit and falls back to the local rules when Jev is slow, a large index runs as a job that can be cancelled.
Jev is a stand-in that answers after a delay or not at all; no device, no HTTP."""
import threading
import time

import pytest

from op_bridge import judge as JU, server as srv, session, sounds as SO
from op_bridge.session import Config


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key-never-sent")
    return str(d)


def _index(home: str, n: int) -> None:
    for i in range(n):
        SO.record_sound(home, f"synth-{i}", {"kind": "synth", "slot": i % 8 + 1, "engine": "dsynth", "name": f"sound {i}",
                                             "tags": ["dark" if i % 2 else "bright", "sustained"], "roles": ["bass" if i % 2 else "lead"]})


@pytest.fixture
def jev(monkeypatch):
    """A stand-in Jev: answers a match after `delay` seconds, or gives up after the request's timeout like urlopen would,
    and remembers how many requests were in flight at once."""
    state = {"delay": 0.0, "calls": 0, "in_flight": 0, "peak": 0, "lock": threading.Lock()}

    def match(candidate, request, timeout=JU.JEV_TIMEOUT):
        with state["lock"]:
            state["calls"] += 1
            state["in_flight"] += 1
            state["peak"] = max(state["peak"], state["in_flight"])
        try:
            if timeout < state["delay"]:
                time.sleep(timeout)
                return None
            time.sleep(state["delay"])
            return (1.0 if "bass" in candidate.get("roles", []) else 0.2), 0.9
        finally:
            with state["lock"]:
                state["in_flight"] -= 1
    monkeypatch.setattr(JU, "jev_match", match)
    return state


def _finished(job_id: str, limit: float = 10.0) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        st = srv.job_status(job_id)
        if st["status"] != "running":
            return st
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} still running after {limit} s")


def test_jev_is_asked_a_few_sounds_at_a_time_and_ranks_by_its_answers(home, jev):
    _index(home, 8)
    jev["delay"] = 0.3
    t0 = time.monotonic()
    out = srv.find_sounds("dark sustained bass", top=4)
    elapsed = time.monotonic() - t0
    assert out["judge"] == "jev" and out["indexed"] == 8 and "fallback" not in out and "job_id" not in out
    assert [r["roles"] for r in out["results"]] == [["bass"]] * 4 and all(r["score"] == 1.0 for r in out["results"])
    assert jev["calls"] == 8 and jev["peak"] == JU.JEV_WORKERS, "every sound was judged, four requests in flight at a time"
    assert elapsed < 8 * 0.3, f"{elapsed:.2f} s: the requests did not go out one after another"


def test_a_tool_call_stays_inside_the_sync_limit_and_falls_back_to_the_local_rules(home, jev, monkeypatch):
    _index(home, 8)
    monkeypatch.setattr(srv, "SYNC_LIMIT", 3.0)
    monkeypatch.setattr(JU, "JEV_TYPICAL_SECONDS", 0.1)   # Jev is expected to be quick, so the call runs inline ...
    jev["delay"] = 5.0                                     # ... and then is not
    t0 = time.monotonic()
    out = srv.find_sounds("dark sustained bass")
    elapsed = time.monotonic() - t0
    assert elapsed < srv.SYNC_LIMIT, f"{elapsed:.2f} s"
    assert out["judge"] == "local" and "local rules" in out["fallback"] and "Jev gave no answer" in out["fallback"]
    assert out["results"] and out["results"][0]["roles"] == ["bass"], "the local rules still rank the request"
    # the caller who insists on waiting gets Jev's full time
    jev["delay"] = 0.05
    assert srv.find_sounds("dark sustained bass", wait=True)["judge"] == "jev"


def test_a_large_index_runs_as_a_job_that_reports_progress_and_can_be_cancelled(home, jev):
    _index(home, 40)
    assert JU.expected_rank_seconds(40) > srv.SYNC_LIMIT >= JU.expected_rank_seconds(8)
    jev["delay"] = 0.02
    out = srv.find_sounds("dark sustained bass", top=3)
    assert out["status"] == "running" and out["kind"] == "find_sounds"
    st = _finished(out["job_id"])
    assert st["status"] == "done" and st["result"]["judge"] == "jev" and st["result"]["indexed"] == 40 and len(st["result"]["results"]) == 3
    assert jev["calls"] == 40
    jev["delay"] = 0.5
    out = srv.find_sounds("dark sustained bass")
    time.sleep(0.2)
    assert "Jev" in srv.job_status(out["job_id"])["stage"]
    st = srv.cancel_job(out["job_id"])
    if st["status"] == "running":
        st = _finished(out["job_id"])
    assert st["status"] == "cancelled" and st["error"] == "cancelled"
    assert srv.find_sounds("dark sustained bass", wait=True)["judge"] == "jev", "wait=true keeps a large ranking in the call"


def test_the_estimate_follows_the_judge(home, monkeypatch):
    assert JU.expected_rank_seconds(0) == 0.0
    assert JU.expected_rank_seconds(5) == 2 * JU.JEV_TYPICAL_SECONDS + 0.5 and JU.expected_rank_seconds(4) == JU.JEV_TYPICAL_SECONDS + 0.5
    cfg = Config.load(); cfg.judge = "local"; cfg.save()
    assert JU.expected_rank_seconds(40) == 0.0, "the local rules take no time"
    cfg.judge = "auto"; cfg.save()
    monkeypatch.delenv("TYPESAFE_API_KEY")
    assert JU.expected_rank_seconds(40) == 0.0, "without a key there is no Jev"
    _index(home, 3)
    out = srv.find_sounds("bright lead")
    assert out["judge"] == "local" and "fallback" not in out and out["results"][0]["roles"] == ["lead"]
