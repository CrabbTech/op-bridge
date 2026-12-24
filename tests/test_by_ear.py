"""A listening model beside the measurements: what it is told, where its words go, and when they count. The real tools on the
software Field, with a made-up model in Google's place."""
import json
import os

import numpy as np
import pytest
import soundfile as sf
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import drums as DR, gemini, hearing as HE, kits as KT, listener as LI, presets as P, server as srv, session
from tests.test_soundcheck import EIGHT
from tests.test_tape import LINE, _field as tape_field
from tests.virtual_field import VirtualField, connect, preset

FLASH = "gemini-3.8-flash"
HEARD_RIGHT = {"chord": "several_notes", "onset": "immediate", "held_note": "steady", "soft_vs_hard": "hard_is_louder"}     # what the software Field plays


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    (d / "secrets.env").write_text("GEMINI_API_KEY=made-up\n")
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(d))
    return str(d)


@pytest.fixture
def google(monkeypatch):
    """Put a made-up model in Google's place: `says` gives its answer to a request, or the error it ends in. Returns the requests."""
    def install(says) -> list[dict]:
        asked: list[dict] = []

        def run(command, request, *args):
            asked.append({**request, "seconds": sf.info(request["audio_path"]).duration})
            answer = says(request)
            if isinstance(answer, Exception):
                raise answer
            return gemini.parse_response({"candidates": [{"content": {"parts": [{"text": json.dumps(answer)}]}, "finishReason": "STOP"}],
                                          "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 300, "thoughtsTokenCount": 200, "totalTokenCount": 1500}},
                                         request["model"], request["schema"])
        monkeypatch.setattr(LI, "run_process", run)
        return asked
    return install


def _filled(schema, **over):
    """An answer that fits a question: the first choice everywhere, and what is given."""
    if schema["type"] == "OBJECT":
        return {name: over.get(name, _filled(field, **over)) for name, field in schema["properties"].items()}
    if schema["type"] == "ARRAY":
        return [_filled(schema["items"], **over) for _ in range(schema.get("minItems", 1))]
    return schema["enum"][0] if "enum" in schema else {"STRING": "words", "INTEGER": 1}[schema["type"]]


def _kit(**labels):
    """An answer about a kit whose keys are all kicks except the named ones."""
    return {"kit": "a small dry kit", "keys": [{"second": n, "label": labels.get(KT.field_key_name(52 + n).replace("#", "s"), "kick"), "words": f"hit {n}"} for n in range(1, 25)]}


def _right(sure, **labels):
    """An answer that says of every key what the bridge measured, except of the named ones."""
    known = {name: label if label in ("kick", "snare", "closed hat", "open hat", "tom", "silent") else "fx" for name, label in sure.items()}
    return {"kit": "a small dry kit", "keys": [{"second": n, "label": labels.get((name := KT.field_key_name(52 + n)).replace("#", "s"), known[name]), "words": f"hit {n}"} for n in range(1, 25)]}


def _proven(home, question, *models):
    os.makedirs(os.path.join(home, "library"), exist_ok=True)
    session.write_json(HE.results_path(home), {"passed": {question.name: list(models)}})


def _soundcheck(place, **kw):
    return srv.soundcheck([place], wait=True, **kw)["checked"][place]


BOTTOM = preset("fm", "big bottom")


def _playing(monkeypatch, **more):
    return connect(monkeypatch, srv, VirtualField({"synth 1": preset("voltage", "organ"), "synth 3": BOTTOM, "drum 2": preset("drum", "cherry"), "drum 4": preset("drum", "vinyl")}, **more))


def test_a_model_hears_the_sound_and_nothing_else(home, monkeypatch, google):
    """Told a name or a number, a model repeats it, so the recording has to speak for itself."""
    _playing(monkeypatch)
    srv._read_slots(srv._cfg(), None, ["synth 3"])
    srv.describe_sound("synth 3", "mellow bass")
    asked = google(lambda request: _filled(HE.SOUND.schema, resembles="a reed organ", character=["warm", "soft"]))
    heard = _soundcheck("synth 3", hear=True)["a_model_heard"]
    told = json.dumps({k: v for k, v in asked[0].items() if k not in ("home", "audio_path")})
    assert not any(word in told for word in ("big bottom", "mellow", "fm", "synth 3")) and asked[0]["model"] == gemini.DEFAULT_MODEL and asked[0]["seconds"] > 19
    assert heard["resembles"] == "a reed organ" and "has not passed our test" in heard["believe_it"] and "controls" not in heard
    assert "a_model_heard" not in srv.sounds()["slots"]["synth 3"] and srv.sounds("synth 3")["a_model_heard"]["resembles"] == "a reed organ", "it is on the page, but not in the table"


def test_the_words_of_a_proven_model_stand_beside_the_humans_in_the_table(home, monkeypatch, google):
    field = _playing(monkeypatch)
    _proven(home, HE.SOUND, FLASH)
    organ = _filled(HE.SOUND.schema, family="organ", resembles="a reed organ", character=["warm", "soft"], controls=HEARD_RIGHT)
    google(lambda request: organ)
    assert _soundcheck("synth 3", hear=True, model=FLASH)["a_model_heard"]["believe_it"] == "as one opinion"
    srv.describe_sound("synth 3", "mellow bass")
    row = srv.sounds()["slots"]["synth 3"]
    assert row["human"] == "mellow bass" and row["a_model_heard"] == "organ, warm, soft, like a reed organ; for bass" and list(srv.sounds(find="reed organ")["found"]["synth"]) == ["big bottom"]
    organ["controls"] = {**HEARD_RIGHT, "chord": "one_note", "onset": "gradual", "held_note": "wobbles"}
    assert "control questions" in _soundcheck("synth 3", hear=True, model=FLASH)["a_model_heard"]["believe_it"]
    assert "a_model_heard" not in srv.sounds()["slots"]["synth 3"], "it missed what was plainly there, so its other words are not shown either"
    organ["controls"] = HEARD_RIGHT
    _soundcheck("synth 3", hear=True, model=FLASH)
    field.take("synth 7", "big bottom", P.preset_bytes(BOTTOM)); field.take("synth 3", "glass", P.preset_bytes(preset("dimension", "glass")))
    srv._read_slots(srv._cfg(), None, ["synth 3", "synth 7"])
    table = srv.sounds()["slots"]
    assert "a_model_heard" not in table["synth 3"] and table["synth 7"]["a_model_heard"].startswith("organ"), "the words go with the sound, not with the slot"


def test_a_soundcheck_is_kept_when_google_fails(home, monkeypatch, google):
    _playing(monkeypatch)
    google(lambda request: RuntimeError("Google is busy (503)"))
    checked = _soundcheck("synth 1")
    assert "busy" in checked["a_model_heard"]["error"] and checked["measured"] and srv.sounds("synth 1")["measured"]
    google(lambda request: {"family": "pad"})
    heard = _soundcheck("synth 1")["a_model_heard"]
    assert heard["answer"] is None and "shape that was asked for" in heard["why"] and heard["usd"] > 0, "a useless answer costs as much"
    silent = google(lambda request: _filled(HE.SOUND.schema, family="unsure", resembles=" ", controls=HEARD_RIGHT))
    _proven(home, HE.SOUND, gemini.DEFAULT_MODEL)
    assert "did not say what the sound is" in _soundcheck("synth 1")["a_model_heard"]["believe_it"] and len(silent) == 1 and "a_model_heard" not in srv.sounds()["slots"]["synth 1"]


def test_the_rolls_of_a_search_are_heard_and_the_best_go_into_the_library(home, monkeypatch, google):
    """The slot has its own sound back afterwards, also with a knob turned that nobody has saved."""
    field = _playing(monkeypatch, firmware="1.7.6")
    srv._read_slots(srv._cfg(), None, ["synth 3"])
    srv.select_sound("synth", 3); srv.set_parameters({"engine1": 99})
    before = {k: v for k, v in field.slots["synth 3"].now.items() if k != "name"}
    fits = [2, 9, 0, 4, 9, 1, 3, 5, 10, 6]
    asked = google(lambda request: {"sounds": [{"heard": f"sound {n}", "fit": fits[n]} for n in (range(8) if "8 synth" in request["system"] else range(8, 10))]})
    out = srv.sound_search("synth 3", "a round bass for dub", "dub", iterations=10, keep=3, wait=True)
    assert sorted(a["seconds"] for a in asked) == [7.0, 25.0] and all("a round bass for dub" in a["system"] and "big bottom" not in a["system"] for a in asked)
    assert [(k["sound"], k["roll"], k["fit"]) for k in out["kept"]] == [("dub", 9, "10 of 10"), ("dub 2", 2, "9 of 10"), ("dub 3", 5, "9 of 10")] and out["picked_by"] == gemini.DEFAULT_MODEL
    assert {k: v for k, v in field.slots["synth 3"].now.items() if k != "name"} == before and field.slots["synth 3"].name == "big bottom"
    assert list(srv.sounds()["set_aside"]) == [out["slot_holds_again"]] and out["slot_holds_again"].startswith("big bottom "), "no roll is taken for something the human has turned"
    page = srv.sounds("dub")
    assert page["agents_noted"][0]["text"].endswith("chosen for: a round bass for dub. Heard as: sound 8") and page["engine"] == "fm" and "how_to_write" not in page
    srv.load_sounds({"synth 1": "dub 2"}, wait=True)
    assert field.slots["synth 1"].name == "dub 2" and field.slots["synth 1"].now["knobs"] != before["knobs"]


def test_without_a_key_or_an_answer_rules_pick_the_roll(home, monkeypatch, google):
    field = _playing(monkeypatch)
    google(lambda request: RuntimeError("Google is busy (503)"))
    out = srv.sound_search("synth 3", "dark bass", "x", iterations=2, keep=1, wait=True)
    assert out["picked_by"].startswith("rules") and "busy" in out["fallback"] and out["kept"][0]["sound"] == "x"
    asked = google(lambda request: RuntimeError("nobody was to be asked"))
    assert "fallback" not in srv.sound_search("synth 3", "dark bass", "y", iterations=2, keep=1, hear=False, wait=True) and not asked
    field.stalls_at = {f"synth/slots/3/{field.slots['synth 3'].name}.aif"}
    with pytest.raises(ToolError, match="stopped answering"):
        srv.sound_search("synth 3", "dark bass", "z", iterations=2, wait=True)
    job = srv.sound_search("synth 3", "dark bass", "z", iterations=16)
    assert job["status"] == "running" and job["expected_seconds"] > 100 and srv.cancel_job(job["job_id"])


def test_with_a_key_saved_every_sound_is_described_once(home, monkeypatch, google):
    """That is what an agent chooses a song's sounds by. The human is not asked for each one, and nothing is paid for twice."""
    field = connect(monkeypatch, srv, VirtualField(patches=dict(enumerate(EIGHT, 1))))
    asked = google(lambda request: _filled(HE.SOUND.schema, resembles="a reed organ", controls=HEARD_RIGHT))
    _proven(home, HE.SOUND, gemini.DEFAULT_MODEL)
    three = ["synth 1", "synth 2", "synth 4"]
    checked = srv.soundcheck(three, wait=True)["checked"]
    assert len(asked) == 3 and all(row["a_model_heard"]["resembles"] == "a reed organ" and row["a_model_heard"]["usd"] > 0 for row in checked.values())
    again = srv.soundcheck(three, wait=True)["checked"]
    assert len(asked) == 3 and again["synth 1"]["a_model_heard"]["believe_it"] == "as one opinion", "with what it said before"
    new = preset("dna", "new")
    field.take("synth 4", "new", P.preset_bytes(new))
    assert srv.soundcheck(three, hear=False, wait=True)["checked"]["synth 4"].get("a_model_heard") is None and len(asked) == 3
    srv.soundcheck(three, wait=True)
    assert len(asked) == 4, "only the new one"
    srv.soundcheck(["synth 1"], hear=True, wait=True)
    assert len(asked) == 5, "asked for by name it is described anew"
    for place in ("synth 7", "synth 8"):
        field.take(place, "twin", P.preset_bytes(preset("dna", "twin", knobs=[5000] * 4 + [0] * 4)))
    srv.describe_sound("synth 1", "muddy under C2", by_human=False)
    both = srv.soundcheck(["synth 1", "synth 7", "synth 8"], wait=True)["checked"]
    assert len(asked) == 6 and both["synth 7"]["a_model_heard"]["resembles"] == both["synth 8"]["a_model_heard"]["resembles"], "one sound in two slots is one question"
    assert both["synth 1"]["agents_noted"] == "muddy under C2", "it says all that the table says"
    os.remove(os.path.join(home, "secrets.env"))
    without = srv.soundcheck(["synth 4", "synth 5"], wait=True)
    assert len(asked) == 6 and "synth 5 sound like" in without["no_model"] and without["checked"]["synth 5"]["measured"]
    with pytest.raises(ToolError, match="Save GEMINI_API_KEY"):
        srv.soundcheck(["synth 5"], hear=True)


def test_a_proven_model_names_the_keys_and_the_human_has_the_last_word(home, monkeypatch, google):
    _playing(monkeypatch)
    _soundcheck("drum 2", hear=False)
    kit = lambda: srv.sounds("drum 2")["kit"]["keys"]
    said = lambda key: kit()[str(DR.key_to_midi(key))]
    names = _right({key["field_name"]: key["label"] for key in kit().values()}, B2="perc", C4="shaker", B3="cowbell")
    google(lambda request: names)
    before = _soundcheck("drum 2")
    assert "not passed our test" in before["a_model_heard"]["believe_it"] and said("C4")["a_model_heard"] == "shaker: hit 20" and said("C4")["source"] == "audio", "nobody has tried this model yet"
    _proven(home, HE.KIT, gemini.DEFAULT_MODEL)
    srv.describe_kit_key(2, "G2", label="side drum", by_human=True)
    heard = _soundcheck("drum 2", hear=True)
    assert heard["roles"]["SH"] == "C4" and heard["roles"]["CB"] == "B3" and said("C4")["label"] == "shaker" and said("G2")["label"] == "side drum", "the human's label stays"
    assert heard["a_model_heard"]["kit"] == "a small dry kit" == srv.sounds()["slots"]["drum 2"]["a_model_heard"]
    assert _soundcheck("drum 2", again=True)["roles"]["SH"] == "C4", "listening again without a model does not lose the names"
    srv.describe_kit_key(2, "B2", label="tambourine", by_human=True)
    assert srv.describe_kit_key(2, others_right=True)["confirmed"] == 22
    assert _soundcheck("drum 2")["roles"]["SH"] == "C4", "the tambourine is not taken for the shaker"
    names["keys"][19]["label"] = "fx"
    _soundcheck("drum 2", hear=True)
    assert said("C4")["label"] == "shaker" and {key["source"] for key in kit().values()} == {"human"}, "what the human confirmed is theirs"
    with pytest.raises(ToolError, match="others_right"):
        srv.describe_kit_key(2, label="kick")


def test_a_model_that_lost_count_names_nothing(home, monkeypatch, google):
    """It calls a key silent that sounds, or its names lie one key beside those as bright as such drums are."""
    _playing(monkeypatch)
    _proven(home, HE.KIT, gemini.DEFAULT_MODEL)
    named = _soundcheck("drum 4", hear=False)
    sure = {key["field_name"]: key["label"] for key in srv.sounds("drum 4")["kit"]["keys"].values()}
    late = _right(sure)
    late["keys"] = [{**key, "label": late["keys"][i - 1]["label"] if i else "fx"} for i, key in enumerate(late["keys"])]
    for answer, why in ((_right(sure, A2="silent", C4="shaker"), "a key off"), (late, "a key off"), ({**late, "keys": [{**k, "label": "perc"} for k in late["keys"]]}, "too few drums")):
        google(lambda request, answer=answer: answer)
        heard = _soundcheck("drum 4", hear=True)
        assert why in heard["a_model_heard"]["believe_it"] and heard["roles"] == named["roles"]
        assert all(key["source"] == "audio" and ("a_model_heard" in key) == (why == "too few drums") for key in srv.sounds("drum 4")["kit"]["keys"].values())


def test_a_mix_is_judged_by_what_it_is_meant_to_do(home, monkeypatch, google):
    """The model gets the main mix; the levels on the separate tracks come from the Mac, because it hears one channel."""
    f = tape_field(monkeypatch)
    f.track = 1
    alone = srv.record_to_tape(LINE, name="bass", track=1)
    f.track = 2
    over = srv.record_to_tape({**LINE, "notes": [{**n, "pitch": "E5"} for n in LINE["notes"]]}, name="melody", track=2)
    assert "mix" not in alone and any("track1" in fact for fact in over["mix"]) and any("track2" in fact for fact in over["mix"])
    question = HE.mix_question("", {})
    asked = google(lambda request: {**_filled(question.schema), "achieved": "partly"})
    said = srv.listen_to_take(over["take_id"], backend="gemini", intent="the melody floats above the bass", wait=True)
    assert "the melody floats above the bass" in asked[0]["system"] and "track1 plays bass; track2 plays melody" in asked[0]["system"] and over["mix"][0] not in asked[0]["system"]
    assert said["measured_over"].startswith("the whole take") and asked[0]["seconds"] == pytest.approx(sf.info(said["evidence"]["source"]).duration, abs=0.1), "all of a short mix is listened to"
    assert said["answer"]["achieved"] == "partly" and said["measured"] == over["mix"] and said["evidence"]["source"].endswith("-mix.wav")
    assert said["believe_it"].startswith("no: ") and "ask the human" in said["believe_it"]
    _proven(home, question, gemini.DEFAULT_MODEL)
    assert srv.listen_to_take(over["take_id"], backend="gemini", intent="the melody floats above the bass", wait=True)["believe_it"] == "as one opinion"
    f.track = 1
    srv.record_to_tape(LINE, name="whistle", track=1, bar=4)
    srv.listen_to_take(over["take_id"], backend="gemini", intent="the melody floats above the bass", wait=True)
    assert "track1 plays bass" in asked[-1]["system"], "what was recorded later is not in this mix"
    google(lambda request: {"heard": "x"})
    assert srv.listen_to_take(over["take_id"], backend="gemini", intent="it floats", wait=True)["believe_it"] == "no: there is no usable answer"
    for wrong, why in (({"intent": " "}, "300 characters"), ({"intent": "x" * 301}, "300 characters"), ({"intent": "it floats", "question": "Is there a kick?"}, "either with intent"), ({"intent": "it floats", "start_s": 60.0}, "less than a second")):
        with pytest.raises(ToolError, match=why):
            srv.listen_to_take(over["take_id"], backend="gemini", wait=True, **wrong)
    google(lambda request: {"heard": "", "achieved": "unsure", "problems": []})
    assert srv.listen_to_take(over["take_id"], backend="gemini", intent="it floats", wait=True)["believe_it"] == "no: it did not say what it hears"
    asked = google(lambda request: {**_filled(question.schema), "achieved": "yes"})
    everything = os.path.join(home, "from-elsewhere-all.wav")
    sf.write(everything, 0.1 * np.random.default_rng(3).standard_normal((3 * 44100, 10)), 44100)
    assert srv.listen_to_take(everything, backend="gemini", intent="it floats", wait=True)["measured"] and "Tracks:" not in asked[0]["system"], "a mix can be named by its path"
    with pytest.raises(ToolError, match="recorded over other tracks"):
        srv.listen_to_take(alone["take_id"], backend="gemini", intent="it grooves", wait=True)
    with pytest.raises(ToolError, match="backend='gemini'"):
        srv.listen_to_take(over["take_id"], intent="it grooves", wait=True)
