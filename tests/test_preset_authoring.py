"""Making synth sounds: from which sound a new one starts, how far its knobs go, what an effect or LFO begins with, and that the
Field takes what comes out as it is. The software Field makes a plain sample of a preset the real one would not have written."""
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import authoring as AU, library as LB, presets as P, server as srv, session
from tests.virtual_field import VirtualField, connect, preset, shelve


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(d))
    shelve(str(d), *(preset(engine, engine) for engine in P.RANGES["synth"]))
    return str(d)


def made(name):
    known = LB.load(session.HOME)
    return P.read_preset(LB.file_of(session.HOME, LB.find(known, name))).meta


def test_every_engine_effect_and_lfo_is_taken_with_its_knobs_at_either_end(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField())
    engines, effects, lfos = (list(P.RANGES[k]) for k in ("synth", "fx", "lfo"))
    assert effects == list(P.START["fx"]) and lfos == list(P.START["lfo"])
    for i, engine in enumerate(engines):
        end = float(i % 2)
        out = srv.author_synth_preset(f"end {i}", engine, slot=f"synth {i % 8 + 1}", fx=effects[i % len(effects)], lfo=lfos[i % len(lfos)], knobs=[end] * 4, adsr=[end] * 4, fx_knobs=[1 - end] * 4, lfo_knobs=[end] * 4)
        assert out["loaded"][f"synth {i % 8 + 1}"]["now"] == f"end {i}", engine
        got = field.slots[f"synth {i % 8 + 1}"].saved.meta
        assert got["type"] == engine and got["fx_active"] and got["lfo_active"] and got["adsr"][:4] == [r[i % 2] for r in P.ENVELOPE_RANGES[:4]]
        if engine != "sampler":
            assert got["knobs"][:4] == [r[i % 2] for r in P.RANGES["synth"][engine]]
    far = preset("cluster", "far"); far.meta["knobs"] = [3071, 0, 512, 3, 0, 0, 0, 0]
    shelve(home, far)
    assert "problem" in srv.load_sounds({"synth 1": "far"}, wait=True)["loaded"]["synth 1"], "one step too far, and this test would notice"


def test_a_new_sound_starts_from_the_factory_one_nobody_has_touched(home):
    shelve(home, preset("dna", "mine", original_folder=None, mtime=1.0, knobs=[1] * 8), preset("dna", "old", mtime=1400000000.0, knobs=[4700] * 8), preset("dna", "new", mtime=1500000000.0))
    shelve(home, preset("dna", "ours", mtime=2.0, knobs=[2] * 8), origin=LB.MADE_HERE)
    out = srv.author_synth_preset("fresh", "dna", knobs=[None, 0.5, None, None])
    assert out["made_from"] == "old" and made("fresh")["knobs"][:4] == [4700, 8704, 4700, 4700] and "original_folder" not in made("fresh")
    assert srv.author_synth_preset("of mine", based_on="mine", knobs=[1.0] * 4)["made_from"] == "mine" and made("of mine")["type"] == "dna"
    same = srv.author_synth_preset("copy", based_on="mine")
    assert same["sound"] == "mine" and "just mine" in same["note"]
    for kw, says in (({}, "name an engine"), ({"engine": "fm", "based_on": "mine"}, "is a dna sound"), ({"engine": "amp"}, "no sound with the engine 'amp'.*human_steps load_preset"), ({"based_on": "nothing"}, "no sound called")):
        with pytest.raises(ToolError, match=says):
            srv.author_synth_preset("x", **kw)


def test_an_effect_starts_the_way_a_factory_preset_has_it(home):
    shelve(home, preset("fm", "echo", fx_type="delay", fx_params=[5000, 6000, 7000, 8000, 0, 0, 0, 0], fx_active=False, lfo_type="value", lfo_params=[1, 2, 3, 4, 0, 0, 0, 0], lfo_active=True))
    srv.author_synth_preset("a", based_on="echo", fx="spring", lfo="random")
    assert made("a")["fx_params"] == list(P.START["fx"]["spring"]) and made("a")["fx_active"] and made("a")["lfo_params"] == list(P.START["lfo"]["random"])
    srv.author_synth_preset("b", based_on="echo", fx="delay", fx_knobs=[None, None, 1.0, None])
    assert made("b")["fx_params"] == [5000, 6000, 16384, 8000, 0, 0, 0, 0] and made("b")["fx_active"] and made("b")["lfo_params"] == [1, 2, 3, 4, 0, 0, 0, 0], "what it has already, set up, stays"
    srv.author_synth_preset("c", based_on="echo", adsr=[1.0, None, None, None])
    assert not made("c")["fx_active"] and made("c")["lfo_active"], "neither is named, so both are as they were"
    srv.author_synth_preset("d", "dimension", fx="delay")
    assert made("d")["fx_params"] == list(P.START["fx"]["delay"]), "8000 on every encoder is what nobody has set up"
    still = srv.author_synth_preset("e", based_on="echo", lfo="tremolo", lfo_knobs=[None, 0.5, 0.5, None])
    assert "moves nothing yet" in still["lfo_hint"] and "lfo_hint" not in srv.author_synth_preset("f", based_on="echo", lfo="tremolo")
    for kw in ({"fx": "flanger"}, {"lfo": "midi"}):
        with pytest.raises(ToolError, match="the bridge can set up"):
            srv.author_synth_preset("x", "fm", **kw)


def test_play_mode_and_glide_reach_the_file(home):
    out = srv.author_synth_preset("lead", "voltage", voice=P.Voice(play_mode="legato", portamento=1.0, volume=0.0), adsr=[0.0, None, 0.5, 1.0])
    assert made("lead")["adsr"] == [64, 10746, 16384, 16320, 9216, 7872, 18432, 3276]
    assert out["voice"]["portamento"] == 7872 and any("play mode legato" in u for u in out["unverified"])


def test_names_are_written_as_the_field_writes_them(home):
    out = srv.author_synth_preset("Très Long Name!", "fm")
    assert out["sound"] == made(out["sound"])["name"] and len(out["sound"]) <= 12 and out["name_truncated"]
    srv.author_synth_preset("twin", "fm", knobs=[0.1] * 4)
    assert srv.author_synth_preset("twin", "fm", knobs=[0.2] * 4)["sound"] == "twin 2"


def test_a_sampler_keeps_its_region(home):
    out = srv.author_synth_preset("vox", "sampler", knobs=[0.0, 0.0, 1.0, 1.0], fx="mother")
    assert made("vox")["knobs"] == made("sampler")["knobs"] and "stay as they were" in out["knobs_left_alone"] and made("vox")["fx_type"] == "mother"


def test_engines_are_listed_with_the_sounds_to_start_from(home):
    shelve(home, preset("fm", "bell", knobs=[5] * 8))
    out = srv.list_engines()
    assert out["to_start_from"]["fm"] == ["bell", "fm"] and set(out["can_be_set_up"]["fx"]) == {"cwo", "delay", "fazer", "grid", "mother", "nitro", "phone", "punch", "spring", "terminal"}


def test_the_check_knows_what_the_field_would_not_have_written():
    assert AU.check_preset(preset("pulse", "x")) == AU.check_preset(preset("drum", "x")) == AU.check_preset(preset("sampler", "x")) == []
    long = preset("pulse", "x"); long.meta["name"] = "a" * 20
    assert AU.check_preset(long)
    for wrong in ({"synth_version": 2}, {"octave": 9}, {"knobs": [0] * 7}, {"fx_type": "nope"}, {"lfo_active": None}, {"adsr": [-1] * 8}):
        assert AU.check_preset(preset("pulse", "x", **wrong)), wrong
