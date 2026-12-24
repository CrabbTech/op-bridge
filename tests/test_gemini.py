"""Google listener tests. All requests are mocked; no network or audio device."""
import contextlib
import datetime
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error

import numpy as np
import pytest
import soundfile as sf

from op_bridge import gemini as G, hearing as H, listener as L

REPO = Path(__file__).resolve().parents[1]
HEARD = {"family": "bass", "resembles": "an FM bass", "character": ["dark", "warm"], "good_for": ["bass"], "registers": {"low": "good", "mid": "good", "high": "thin"},
         "write": "Short single notes.", "avoid": "Chords.", "flaws": ["none"],
         "controls": {"chord": "one_note", "onset": "immediate", "held_note": "steady", "soft_vs_hard": "hard_is_louder"}}


def payload(finish="STOP", text="A soft repeated pulse."):
    return {"candidates": [{"content": {"parts": [
        {"text": "private reasoning", "thought": True}, {"text": text}]}, "finishReason": finish}],
        "modelVersion": "test-version", "usageMetadata": {
            "promptTokenCount": 400, "candidatesTokenCount": 100,
            "thoughtsTokenCount": 500, "totalTokenCount": 1000}}


class Google:
    """Google's end of the wire. A request comes the whole way from the listener, through what the child process does, up to the
    network; it keeps what it was sent and answers with `text`."""
    def __init__(self, monkeypatch, text):
        self.sent, self.text = [], text
        monkeypatch.setattr(G.urllib.request, "build_opener", lambda *a: self)
        monkeypatch.setattr(L, "run_process", self.child)

    def open(self, request, timeout):
        self.sent.append(request)
        return io.BytesIO(json.dumps(payload(text=self.text)).encode())

    def child(self, command, request, *args):
        assert command[-2:] == ["-m", "op_bridge.gemini"] and "made-up-key" not in json.dumps([command, request])
        out, stdin = io.StringIO(), sys.stdin
        sys.stdin = io.StringIO(json.dumps(request))
        try:
            with contextlib.redirect_stdout(out):
                G.main()
        finally:
            sys.stdin = stdin
        event = json.loads(out.getvalue())
        if event.pop("type") == "error":
            raise RuntimeError(event["message"])
        return event


@pytest.fixture
def recording(tmp_path):
    """A home with a key in it, and a recording whose name says what it is."""
    (tmp_path / "secrets.env").write_text("GEMINI_API_KEY=made-up-key\n")
    wav = tmp_path / "synth-3-big-bottom-C4.wav"
    sf.write(wav, .2*np.sin(np.arange(32000)*.1), 16000)
    return wav


def test_a_new_key_in_the_file_counts_at_once_and_one_in_the_environment_never(tmp_path, monkeypatch):
    """What is in the environment is inherited by every program that is started."""
    monkeypatch.setenv("GEMINI_API_KEY", "stale-test-key")
    secret = tmp_path / "secrets.env"
    with pytest.raises(RuntimeError, match="set-secret.sh"):
        G.api_key(tmp_path)
    secret.write_text('# credentials\nOTHER=value\nGEMINI_API_KEY="first-test-key"\n')
    assert G.api_key(tmp_path) == "first-test-key"
    secret.write_text("GEMINI_API_KEY=second-test-key\n")
    assert G.api_key(tmp_path) == "second-test-key"
    secret.write_text("GEMINI_API_KEY=\n")
    with pytest.raises(RuntimeError):
        G.api_key(tmp_path)


def test_status_never_calls_network_or_exposes_key(tmp_path, monkeypatch):
    (tmp_path / "secrets.env").write_text("GEMINI_API_KEY=" + "secret-test-marker")
    monkeypatch.setattr(G, "generate", lambda *a: pytest.fail("status must not contact Google"))
    status = L.status(tmp_path, backend="gemini")
    assert status["configured"] and status["authenticated"] is None
    assert "secret-test-marker" not in json.dumps(status)


def test_parse_excludes_thoughts_and_counts_their_cost():
    result = G.parse_response(payload(), "gemini-3.1-pro-preview")
    assert result["observations"] == "A soft repeated pulse."
    assert result["usable"] and result["model_version"] == "test-version"
    assert result["estimated_cost"]["usd"] == pytest.approx(.008)
    assert result["estimated_cost"]["output_including_thinking_tokens"] == 600


@pytest.mark.parametrize("body", [payload("MAX_TOKENS"), payload("SAFETY", ""),
                                  {"promptFeedback": {"blockReason": "SAFETY"}}])
def test_incomplete_response_is_not_a_usable_review(body):
    result = G.parse_response(body, "gemini-3.8-flash")
    assert not result["usable"]
    assert "automatic retry" in result["assessment"]


@pytest.mark.parametrize("body", [[], {"candidates": [[], {}]}, {"candidates": [None]},
                                  {"candidates": [{"content": {"parts": [None]}}]}])
def test_malformed_response_rejected(body):
    with pytest.raises(RuntimeError):
        G.parse_response(body, "gemini-3.8-flash")


def test_cost_uses_total_if_thinking_breakdown_missing():
    usage = payload()["usageMetadata"]
    del usage["thoughtsTokenCount"]
    old = G.estimate_cost("gemini-3.8-flash", usage, datetime.date(2026, 9, 29))
    new = G.estimate_cost("gemini-3.8-flash", usage, datetime.date(2027, 1, 1))
    assert old["output_including_thinking_tokens"] == 600
    assert new["usd"] == 2 * old["usd"]
    assert G.estimate_cost("gemini-4-carbon", usage)["usd"] == pytest.approx(.0136)
    assert G.estimate_cost("gemini-3.8-flash", {}) is None


def test_google_transport_is_bounded_and_has_no_metadata_or_url_key(tmp_path, monkeypatch):
    (tmp_path / "secrets.env").write_text("GEMINI_API_KEY=" + "dummy-test-credential")
    wav = tmp_path / "private-song-name.wav"
    wav.write_bytes(b"RIFF-test")
    seen = []
    class Opener:
        def open(self, request, timeout):
            body = json.loads(request.data)
            assert "dummy-test-credential" not in request.full_url
            assert request.get_header("X-goog-api-key") == "dummy-test-credential"
            assert request.full_url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"
            assert "private-song-name" not in json.dumps(body)
            assert body["generationConfig"]["maxOutputTokens"] == 2048
            assert len(body["contents"][0]["parts"]) == 2
            seen.append(timeout)
            return io.BytesIO(json.dumps(payload()).encode())
    monkeypatch.setattr(G.urllib.request, "build_opener", lambda *a: Opener())
    result = G.generate(tmp_path, wav, "Describe the clip.", "gemini-3.8-flash", 2048, 25)
    assert result["usable"] and seen == [25]
    assert G._NoRedirect().redirect_request(None, None, 302, "", {}, "https://other.example") is None


@pytest.mark.parametrize("status", [400, 403, 429, 500])
def test_provider_errors_redact_headers_and_body_without_retry(tmp_path, monkeypatch, status):
    (tmp_path / "secrets.env").write_text("GEMINI_API_KEY=" + "secret-marker")
    wav = tmp_path / "excerpt.wav"
    wav.write_bytes(b"RIFF-test")
    calls = []
    class Opener:
        def open(self, request, timeout):
            calls.append(1)
            raise urllib.error.HTTPError(request.full_url, status, "secret-marker", {}, io.BytesIO(b"secret-marker"))
    monkeypatch.setattr(G.urllib.request, "build_opener", lambda *a: Opener())
    with pytest.raises(RuntimeError) as error:
        G.generate(tmp_path, wav, "Describe", "gemini-3.8-flash", 2048, 25)
    assert str(status) in str(error.value) and "secret-marker" not in str(error.value)
    assert len(calls) == 1


def test_cloud_silence_skips_upload_without_local_install(tmp_path, monkeypatch):
    (tmp_path / "secrets.env").write_text("GEMINI_API_KEY=" + "test-key")
    monkeypatch.setattr(L, "status", lambda *a: pytest.fail("cloud must not require local installation"))
    monkeypatch.setattr(L, "run_process", lambda *a: pytest.fail("silence must not upload"))
    source = tmp_path / "silence.wav"
    sf.write(source, np.zeros(16000), 16000)
    result = L.listen(tmp_path, source, tmp_path / "reviews", seconds=1, backend="gemini")
    assert not result["model_invoked"] and not result["cloud_upload"]


def test_cloud_dispatch_and_evidence_are_explicit(tmp_path, monkeypatch):
    (tmp_path / "secrets.env").write_text("GEMINI_API_KEY=" + "test-key")
    seen = []
    def run(command, request, *args):
        assert "test-key" not in json.dumps([command, request])
        seen.append(request)
        return G.parse_response(payload(), request["model"])
    monkeypatch.setattr(L, "run_process", run)
    source = tmp_path / "source.wav"
    sf.write(source, .2*np.sin(np.arange(16000)*.1), 16000)
    result = L.listen(tmp_path, source, tmp_path / "reviews", seconds=1, backend="gemini", model="gemini-3.1-pro-preview")
    assert result["usable"] and result["cloud_upload"] and result["model_invoked"]
    assert seen[0]["max_tokens"] == 2048
    assert result["evidence"]["model_input_subtype"] == "PCM_16"
    assert json.loads(Path(result["report"]).read_text())["estimated_cost"]


def test_a_sound_is_asked_about_blind_and_the_answer_comes_back_parsed(tmp_path, monkeypatch, recording):
    google = Google(monkeypatch, json.dumps(HEARD))
    result = L.listen(tmp_path, recording, tmp_path / "reviews", seconds=2, backend="gemini", model="gemini-3.8-flash", system=H.SOUND.system, schema=H.SOUND.schema)
    request, = google.sent
    body = json.loads(request.data)
    assert body["systemInstruction"] == {"parts": [{"text": H.SOUND.system}]}
    assert body["generationConfig"]["responseMimeType"] == "application/json" and body["generationConfig"]["responseSchema"] == H.SOUND.schema
    assert body["contents"][0]["parts"].pop(0)["inlineData"]["mimeType"] == "audio/wav"
    text = json.dumps(body).replace("synthesizer", "")
    assert not [word for word in ("synth", "big", "bottom", "C4", str(tmp_path)) if word in text], "told a name, a model repeats it"
    review = json.loads(Path(result["report"]).read_text())
    assert result["usable"] and result["answer"] == review["answer"] == HEARD and review["observations"] == "" and review["system"] == H.SOUND.system
    kept = [path for path in tmp_path.rglob("*") if path.is_file() and path.name != "secrets.env"]
    assert len(kept) >= 3 and not [path for path in kept if b"made-up-key" in path.read_bytes()], "the key goes to Google and nowhere else"


def test_an_answer_that_comes_in_pieces_is_put_together_as_it_was():
    body, text = payload(), json.dumps(HEARD)
    body["candidates"][0]["content"]["parts"][1:] = [{"text": text[:50]}, {"text": text[50:]}]        # cut inside a word
    assert G.parse_response(body, "gemini-3.8-flash", H.SOUND.schema)["answer"] == HEARD


@pytest.mark.parametrize("text, says", [
    ("It sounds like a bass.", "not JSON"), (json.dumps(HEARD)[:-40], "not JSON"), pytest.param("[" * 50000, "not JSON", id="nested"), (json.dumps({**HEARD, "family": "tuba"}), "family is 'tuba'"),
    (json.dumps({k: v for k, v in HEARD.items() if k != "controls"}), "no controls"), (json.dumps({**HEARD, "character": ["dark"]}), "character has 1 entries"),
    (json.dumps({**HEARD, "registers": {**HEARD["registers"], "high": True}}), "registers.high"), (json.dumps({**HEARD, "name": "big bottom"}), "'name'")])
def test_an_answer_of_another_shape_is_kept_as_it_came_and_not_used(tmp_path, monkeypatch, recording, text, says):
    google = Google(monkeypatch, text)
    result = L.listen(tmp_path, recording, tmp_path / "reviews", seconds=2, backend="gemini", schema=H.SOUND.schema)
    assert not result["usable"] and result["answer"] is None and result["observations"] == text[:20_000] and says in result["assessment"], result["assessment"]
    assert len(google.sent) == 1 and result["estimated_cost"]["usd"] > 0, "it is neither mended nor asked for again, and it is paid for"


def test_silence_has_no_answer_and_is_not_sent(tmp_path, monkeypatch, recording):
    google = Google(monkeypatch, json.dumps(HEARD))
    sf.write(recording, np.zeros(32000), 16000)
    result = L.listen(tmp_path, recording, tmp_path / "reviews", seconds=2, backend="gemini", schema=H.SOUND.schema)
    assert not google.sent and result["answer"] is None and not result["usable"] and "silent" in result["observations"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="the script needs bash")
def test_the_key_script_takes_no_key_for_a_name(tmp_path):
    """Somebody typed the key where the name goes. It was saved as a name, which no program that lists names takes for a secret."""
    def save(*args, typed):
        return subprocess.run(["bash", str(REPO / "scripts" / "set-secret.sh"), *args], input=typed + "\n", env={**os.environ, "HOME": str(tmp_path)}, capture_output=True, text=True)
    store = tmp_path / "Music" / "op-bridge" / "secrets.env"
    for wrong in (["made-up-key-1"], ["GEMINI_API_KEY", "made-up-key-1"], ["GEMINI_API_KEY=made-up-key-1"], ["MADE_UP_KEY_1"], []):
        out = save(*wrong, typed="made-up-key-1")
        assert out.returncode and not store.exists() and "Nothing was saved" in out.stderr, wrong
        assert "key-1" not in out.stdout + out.stderr and "KEY_1" not in out.stderr and ("shell's history" in out.stderr) == bool(wrong), "what was typed is not repeated"
    os.makedirs(store.parent)
    store.write_text("ANOTHER_KEY=made-up-key-2\n")
    for key in ("made-up-key-1", "made-up-key-3"):
        out = save("GEMINI_API_KEY", typed=key)
        assert out.returncode == 0 and "made-up" not in out.stdout + out.stderr
    assert store.read_text().splitlines() == ["ANOTHER_KEY=made-up-key-2", "GEMINI_API_KEY=made-up-key-3"] and store.stat().st_mode & 0o777 == 0o600
    assert G.api_key(store.parent) == "made-up-key-3"


@pytest.mark.skipif(not (REPO / ".git").exists(), reason="not a checkout")
def test_git_takes_no_file_a_key_may_be_in():
    """Everything under tests/fixtures is let in again after the rules against key files."""
    folders, names = ("", "scripts/", "src/op_bridge/", "tests/fixtures/", "tests/fixtures/a/b/"), ("secrets.env", "my.env", ".env", ".env.local")
    paths = [folder + name for folder in folders for name in names]
    ignored = subprocess.run(["git", "check-ignore", "--no-index", *paths], cwd=REPO, capture_output=True, text=True).stdout.split()
    assert set(ignored) == set(paths)
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.splitlines()
    assert not [path for path in tracked if path.endswith(".env") or os.path.basename(path).startswith(".env")]


def test_pcm_conversion_preserves_source_measurements_and_avoids_clipping(tmp_path):
    source, dest = tmp_path / "source.wav", tmp_path / "excerpt.wav"
    sf.write(source, 1.5*np.sin(np.arange(16000)*.1), 16000, subtype="FLOAT")
    result = L.prepare_excerpt(source, dest, 0, 1, pcm16=True)
    assert result["measured"]["sample_peak_dbfs"] > 3
    assert result["measured"]["clipped_sample_fraction"] > 0
    assert result["model_input_gain"] < 1
    assert np.max(np.abs(sf.read(dest)[0])) < 1


def test_defaults_never_upload_and_invalid_routing_is_rejected():
    assert L.validate_options(0, 15, "Describe", None, 60) == (256, None)
    with pytest.raises(ValueError):
        L.validate_options(0, 15, "Describe", None, 60, model="gemini-3.8-flash")
    with pytest.raises(ValueError):
        L.validate_options(0, 15, "Describe", None, 60, "gemini", "arbitrary-url")
    with pytest.raises(ValueError):
        L.validate_options(0, 15, "Describe", 5000, 60, "gemini")
    assert L.validate_options(0, 15, "Describe", None, 60, "gemini", schema=H.KIT.schema)[0] == 4096, "JSON that is cut short is lost"


def test_a_saved_key_is_found_when_it_is_used_and_reaches_no_other_program(tmp_path):
    """Keys used to be copied into the environment at the start, which every program the bridge starts inherits."""
    (tmp_path / "secrets.env").write_text("GEMINI_API_KEY=not-a-real-key\nANOTHER_KEY=nor-is-this\n")
    script = ("import os, subprocess, sys; from op_bridge import gemini, server\n"
              "assert gemini.status(server.HOME)['configured']\n"
              "print(subprocess.run([sys.executable, '-c', 'import os; print(sorted(k for k, v in os.environ.items() if \"real-key\" in v or \"nor-is\" in v))'], capture_output=True, text=True).stdout)")
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")} | {"OP_BRIDGE_HOME": str(tmp_path)}
    out = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stderr[-800:]
