"""No answer larger than a client takes: claude.ai and Claude Desktop hold about 150,000 characters of one tool result.
list_takes shows the newest of a long session and counts the rest, and hear_take sends an MP3 that fits, cut where it has to
be, with full quality only when asked. Real files in a home of the test's own; no test opens the device."""
import base64
import io
import json
import os

import numpy as np
import pytest
import soundfile as sf
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import server as srv, session
from op_bridge.session import Config, session_dir

KINDS = ("take", "audition", "tape", "sequencer", "vocoder", "input")


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


def _take(tid: str, seconds: float = 0.1, sr: int = 48000, channels: int = 2, kind: str = "take", age: int = 0) -> str:
    """A saved take of the current session, WAV and record: noise, which no codec makes small, last written `age` seconds ago."""
    d = os.path.join(session_dir(Config.load().current_session), "takes")
    x = (0.25 * np.random.default_rng(1).standard_normal((int(seconds * sr), channels))).astype("float32")
    wav = os.path.join(d, tid + ".wav")
    sf.write(wav, x, sr, subtype="FLOAT")
    record = os.path.join(d, tid + ".json")
    session.write_json(record, {"id": tid, "kind": kind, "score": {"tempo": 100}, "analysis": {"peak_db": -6.0, "notes_heard": 2}, "wav": wav})
    os.utime(record, (1_800_000_000 - age,) * 2)
    return wav


def _go_on(text: str):
    """What the call gives that a cut answer names, run as it is written."""
    call = text.split("answer (150,000 characters). ")[1].removesuffix(" goes on from there.")
    assert call.startswith('hear_take("'), text
    return eval(call, {"hear_take": srv.hear_take})


def _mp3(block) -> tuple[np.ndarray, int]:
    assert block.type == "audio" and block.mime_type == "audio/mpeg"
    x, sr = sf.read(io.BytesIO(base64.b64decode(block.data)), always_2d=True)
    assert x.shape[1] == 1, "mono"
    return x, sr


# --------------------------------------------------------------------------- list_takes

def test_list_takes_shows_the_newest_thirty_and_counts_them_all(home):
    for n in range(45):                                         # take-00 is the oldest
        _take(f"take-{n:02d}", kind=KINDS[n % 6], age=45 - n)
    out = srv.list_takes()
    assert out["total"] == 45 and [t["id"] for t in out["takes"]] == [f"take-{n:02d}" for n in range(15, 45)], "the newest 30, the oldest of them first"
    assert out["takes"][-1] == {"id": "take-44", "kind": "tape", "seconds": 0.1, "notes_heard": 2, "peak_db": -6.0, "tape_track": None}
    assert set(out) == {"takes", "total"}
    few = srv.list_takes(limit=3)
    assert few["total"] == 45 and [t["id"] for t in few["takes"]] == ["take-42", "take-43", "take-44"]
    assert [t["id"] for t in srv.list_takes(limit=200)["takes"]] == [f"take-{n:02d}" for n in range(45)], "a limit above what there is shows all"


def test_list_takes_of_one_kind_counts_that_kind_alone(home):
    for n in range(45):
        _take(f"take-{n:02d}", kind=KINDS[n % 6], age=45 - n)
    tapes = srv.list_takes(kind="tape")
    assert tapes["total"] == 8 and [t["id"] for t in tapes["takes"]] == [f"take-{n:02d}" for n in range(2, 45, 6)] and {t["kind"] for t in tapes["takes"]} == {"tape"}
    two = srv.list_takes(kind="tape", limit=2)
    assert two["total"] == 8 and [t["id"] for t in two["takes"]] == ["take-38", "take-44"], "the limit counts the takes of that kind, not the ones looked through"
    assert sum(srv.list_takes(kind=k)["total"] for k in KINDS) == 45


def test_list_takes_reads_only_the_records_it_shows(home, monkeypatch):
    for n in range(45):
        _take(f"take-{n:02d}", age=45 - n)
    read, opened = [], []
    monkeypatch.setattr(srv, "read_json", lambda path, _read=srv.read_json: read.append(path) or _read(path))
    monkeypatch.setattr(sf, "info", lambda path, _info=sf.info: opened.append(path) or _info(path))
    assert srv.list_takes(limit=5)["total"] == 45 and len(read) == 5 and len(opened) == 5, "a long session costs five records and five WAV headers, not all"
    del read[:], opened[:]
    assert srv.list_takes(kind="take", limit=5)["total"] == 45 and len(read) == 45 and len(opened) == 5, "a kind is in the record, so all are read, but no more WAVs opened"


def test_the_longest_list_of_takes_fits_in_one_answer(home):
    for n in range(210):
        _take(f"a-rather-long-name-for-a-take-of-the-session-20261224-0300{n:03d}", kind="audition", age=210 - n)
    out = srv.list_takes(limit=200)
    assert out["total"] == 210 and len(out["takes"]) == 200
    assert len(json.dumps(out, indent=2)) < srv.RESULT_CHARS / 3, "200 rows, as the SDK writes them out"
    assert len(srv._server._tool_manager.get_tool("list_takes").fn_metadata.convert_result(out).model_dump_json(by_alias=True)) < srv.RESULT_CHARS * 2 / 3, \
        "and as they go out, which is twice: as text and as structured content"
    assert len(json.dumps(srv.list_takes(), indent=2)) < 8000, "and what comes unasked is small"


# --------------------------------------------------------------------------- hear_take

def test_hear_take_sends_ten_seconds_as_a_mono_mp3_a_twentieth_the_size(home):
    _take("take-long", seconds=30.0)
    audio, text = srv.hear_take("take-long")
    x, sr = _mp3(audio)
    assert sr == 48000 and abs(len(x) / sr - 10.0) < 0.1
    assert 100_000 < len(audio.data) < 110_000, "64 kbit/s: about 10,700 characters a second, against 256,000 for the WAV"
    assert text == "0.00 to 10.00 s of the 30.00 s of take-long, MP3, channels 1 and 2 mixed to mono."
    wav, _ = srv.hear_take("take-long", format="wav")
    assert len(wav.data) > 20 * len(audio.data)


def test_hear_take_cuts_what_does_not_fit_and_says_where_to_go_on(home):
    _take("take-long", seconds=30.0)
    audio, text = srv.hear_take("take-long", start_s=2.0, seconds=30.0)
    x, sr = _mp3(audio)
    kept = len(x) / sr
    assert len(audio.data) <= srv.HEAR_CHARS and len(audio.data) + len(text) < srv.RESULT_CHARS
    assert 12.5 < kept < 13.2, "as much as fits, not a token of it"
    end = float(text.split(" s of")[0].split(" to ")[1])
    assert abs(end - 2.0 - kept) < 0.1 and text.startswith("2.00 to ")
    assert f"That is {end - 2.0:.2f} of the 28.00 s asked for" in text and "150,000 characters" in text
    assert text.endswith(f'hear_take("take-long", start_s={end:.2f}, seconds={30.0 - end:.2f}) goes on from there.')
    more, more_text = _go_on(text)
    assert more_text.startswith(f"{end:.2f} to ") and "of the 28.00 s" not in more_text, "the call it names takes up where this one stopped"
    last, last_text = _go_on(more_text)
    assert last_text == f"{float(more_text.split(' s of')[0].split(' to ')[1]):.2f} to 30.00 s of the 30.00 s of take-long, MP3, channels 1 and 2 mixed to mono.", "and going on brings all that was asked for"


def test_the_call_that_goes_on_is_for_the_same_channels(home):
    wav = _take("stems", seconds=30.0, channels=4)
    whole, _ = sf.read(wav, always_2d=True)
    audio, text = srv.hear_take("stems", seconds=30.0, channels=[3, 4])
    assert "channels 3 and 4 mixed to mono" in text and ", channels=[3, 4]) goes on from there." in text
    more, more_text = _go_on(text)
    assert "channels 3 and 4 mixed to mono" in more_text, "not the first two, which is other audio"
    x, sr = _mp3(more)
    start = round(float(more_text.split(" to ")[0]) * sr)
    meant, other = whole[start:start + len(x), 2:4].mean(axis=1), whole[start:start + len(x), 0:2].mean(axis=1)
    assert abs(np.corrcoef(x[:len(meant), 0], meant)[0, 1]) > 5 * abs(np.corrcoef(x[:len(other), 0], other)[0, 1])


def test_hear_take_as_wav_keeps_every_sample_and_channel_asked_for(home):
    _take("take-long", seconds=30.0)
    audio, text = srv.hear_take("take-long", seconds=30.0, format="wav")
    raw = io.BytesIO(base64.b64decode(audio.data))
    assert audio.mime_type == "audio/wav" and sf.info(raw).subtype == "PCM_16"
    raw.seek(0)
    x, sr = sf.read(raw, always_2d=True)
    assert x.shape == (30 * 48000, 2) and sr == 48000 and len(audio.data) > srv.RESULT_CHARS, "full quality is as large as it is"
    assert text == "0.00 to 30.00 s of the 30.00 s of take-long, 16-bit WAV, channels 1 and 2."


def test_hear_take_of_one_channel_and_of_a_rate_an_mp3_does_not_have(home):
    _take("stem", seconds=2.0, sr=96000, channels=4)
    audio, text = srv.hear_take("stem", channels=[3])
    x, sr = _mp3(audio)
    assert sr == 48000 and abs(len(x) / sr - 2.0) < 0.1, "96 kHz is brought to 48"
    assert text == "0.00 to 2.00 s of the 2.00 s of stem, MP3, channel 3."
    assert srv.hear_take("stem", channels=[3], format="wav")[1] == "0.00 to 2.00 s of the 2.00 s of stem, 16-bit WAV, channel 3."
    with pytest.raises(ToolError, match=r"channels \[5\] do not exist; the file has 4"):
        srv.hear_take("stem", channels=[1, 5])


def test_hear_take_has_the_full_bit_rate_and_the_treble_at_a_low_sample_rate_too(home):
    """An MP3 at 22.05 kHz gets 24 kbit/s and nothing above 6 kHz, so such a file goes to 48 kHz like one at 96."""
    d = os.path.join(session_dir(Config.load().current_session), "takes")
    t = np.arange(30 * 22050) / 22050
    sf.write(os.path.join(d, "low.wav"), (0.3 * np.sin(2 * np.pi * 9000 * t)).astype("float32"), 22050, subtype="FLOAT")
    audio, text = srv.hear_take("low", seconds=30.0)
    x, sr = _mp3(audio)
    assert sr == 48000 and 12.5 < len(x) / sr < 13.2 and "goes on from there" in text, "64 kbit/s, and so the same 13 s"
    spectrum = np.abs(np.fft.rfft(x[sr:2 * sr, 0]))
    assert int(np.argmax(spectrum)) == 9000 and spectrum[9000] > 0.25 * sr / 2, "the 9 kHz tone is still there"


def test_two_channels_that_cancel_each_other_are_not_sent_as_silence(home):
    d = os.path.join(session_dir(Config.load().current_session), "takes")
    t = np.arange(2 * 48000) / 48000
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32")
    sf.write(os.path.join(d, "wide.wav"), np.stack([0.8 * tone, -tone], axis=1), 48000, subtype="FLOAT")
    audio, text = srv.hear_take("wide")
    x, _ = _mp3(audio)
    assert text == "0.00 to 2.00 s of the 2.00 s of wide, MP3, channel 2 alone, the loudest: channels 1 and 2 cancel each other when mixed to mono."
    assert 0.25 < np.max(np.abs(x)) < 0.35, "the louder of the two, as it is"
    sf.write(os.path.join(d, "narrow.wav"), np.stack([tone, 0.2 * tone], axis=1), 48000, subtype="FLOAT")
    assert srv.hear_take("narrow")[1].endswith("MP3, channels 1 and 2 mixed to mono.")
    sf.write(os.path.join(d, "silent.wav"), np.zeros((48000, 2), dtype="float32"), 48000, subtype="FLOAT")
    assert srv.hear_take("silent")[1].endswith("MP3, channels 1 and 2 mixed to mono."), "silence cancels nothing"


def test_a_sample_that_is_no_number_is_refused_and_the_server_lives(home):
    """The MP3 encoder ends the process on a NaN, which no tool error could report."""
    d = os.path.join(session_dir(Config.load().current_session), "takes")
    for name, bad in (("nan", np.nan), ("inf", np.inf)):
        x = np.zeros((48000, 2), dtype="float32"); x[100, 0] = bad
        sf.write(os.path.join(d, name + ".wav"), x, 48000, subtype="FLOAT")
        with pytest.raises(ToolError, match='no numbers.*format="wav" sends it as it is'):
            srv.hear_take(name)
        assert srv.hear_take(name, channels=[2])[1].endswith("MP3, channel 2."), "the channel that is whole can be heard"
        assert srv.hear_take(name, format="wav")[0].mime_type == "audio/wav"
    with pytest.raises(ValueError, match="no numbers"):
        srv._mp3(np.array([0.0, np.nan], dtype="float32"), 48000)


def test_hear_take_says_what_to_do_where_no_mp3_can_be_written(home, monkeypatch):
    _take("take-short", seconds=1.0)
    monkeypatch.setattr(sf, "available_formats", lambda: {"WAV": "WAV (Microsoft)"})
    with pytest.raises(ToolError, match='writes no MP3; format="wav" sends the excerpt uncompressed'):
        srv.hear_take("take-short")
    assert srv.hear_take("take-short", format="wav")[0].mime_type == "audio/wav"


def test_whatever_fits_is_measured_not_reckoned(home, monkeypatch):
    """The cut goes by the size of what was encoded, so a bit rate other than the one meant still fits."""
    twice = lambda x, sr, _mp3=srv._mp3: _mp3(x, sr) * 2                     # an encoder at 128 kbit/s, as far as size goes
    monkeypatch.setattr(srv, "_mp3", twice)
    data, frames = srv._fits((0.25 * np.random.default_rng(3).standard_normal(20 * 48000)).astype("float32"), 48000)
    assert 4 * -(-len(data) // 3) <= srv.HEAR_CHARS and 6.0 < frames / 48000 < 6.6, "half the seconds, then"
    monkeypatch.undo()
    x = (0.25 * np.random.default_rng(2).standard_normal(20 * 48000)).astype("float32")
    data, frames = srv._fits(x, 48000, chars=20_000)
    assert 4 * -(-len(data) // 3) <= 20_000 and 1.6 < frames / 48000 < 1.9
    whole, frames = srv._fits(x[:48000], 48000)
    assert frames == 48000 and sf.info(io.BytesIO(whole)).format == "MP3"


@pytest.mark.anyio
async def test_no_answer_of_either_tool_is_larger_than_claude_takes(home):
    """As a client gets them: the whole result on the wire, not the audio alone."""
    for n in range(40):
        _take(f"take-{n:02d}", seconds=30.0 if n == 39 else 0.1, age=40 - n)
    async with Client(srv._server) as c:
        heard = await c.call_tool("hear_take", {"id": "take-39", "seconds": 30})
        assert not heard.is_error and [b.type for b in heard.content] == ["audio", "text"] and "goes on from there" in heard.content[1].text
        assert 130_000 < len(heard.model_dump_json(by_alias=True)) < srv.RESULT_CHARS
        assert len((await c.call_tool("hear_take", {"id": "take-39"})).model_dump_json(by_alias=True)) < srv.RESULT_CHARS
        listed = await c.call_tool("list_takes", {})
        assert not listed.is_error and len(listed.model_dump_json(by_alias=True)) < 12_000
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert tools["hear_take"].input_schema["properties"]["format"] == {"default": "mp3", "enum": ["mp3", "wav"], "type": "string",
                                                                           "description": "mp3: mono, sized to fit one answer; wav: 16-bit, every channel asked for, any size"}
        assert tools["hear_take"].output_schema is None
        takes = tools["list_takes"].input_schema["properties"]
        assert takes["limit"]["default"] == 30 and takes["limit"]["maximum"] == 200 and {*KINDS, "seed"} == set(takes["kind"]["anyOf"][0]["enum"])
