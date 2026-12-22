"""The effects tools: every knob name on the software Field, then the fazer against the connected one. The fazer's encoders
are named in the manual (frequency, feedback, speed, depth; its device page shows pictures) and were measured: set_effect
takes its speed in Hz and the device must sweep at that rate, and depth 0 must be dry."""
import os
import time

import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import effects as FX, presets as P, session
from op_bridge import server as srv
from op_bridge.analysis import modulation_rate
from op_bridge.device import Field
from op_bridge.session import Config
from tests.conftest import needs_field
from tests.virtual_field import VirtualField, connect

C4 = 261.63


@pytest.fixture
def field(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d)); monkeypatch.setattr(srv, "HOME", str(d))
    monkeypatch.setattr(P, "find_field_volume", lambda: None)
    return connect(monkeypatch, srv, VirtualField())


@pytest.mark.parametrize("fx_type", sorted(FX.EFFECTS))
def test_every_knob_of_an_effect_reaches_its_own_encoder(field, fx_type):
    names = FX.labels(fx_type)
    knobs = {name: 10 * (i + 1) for i, name in enumerate(names)}
    assert len(knobs) == 4, "four names, all different"
    assert srv.set_effect(knobs, fx_type=fx_type)["set"] == knobs
    assert field.ccs() == [(54, 10), (55, 20), (56, 30), (57, 40)]
    field.log.clear()
    assert srv.set_master_effect(knobs, fx_type=fx_type)["set"] == knobs
    assert field.ccs() == [(70, 10), (71, 20), (72, 30), (73, 40)]
    field.log.clear()
    srv.set_effect({"4": 99}, fx_type=fx_type)
    assert field.ccs() == [(57, 99)]


def test_effect_knobs_by_other_names_and_refusals(field):
    assert srv.set_effect({"lows": 5, "highs": 120}, fx_type="nitro")["set"] == {"frequency (lows)": 5, "frequency (highs)": 120}
    assert field.ccs() == [(54, 5), (57, 120)]
    field.log.clear()
    assert srv.set_master_effect({"rate_hz": 2.0}, fx_type="fazer") == {"master_effect": "fazer", "set": {"speed": 85}, "rate_hz": 2.0}
    assert field.ccs() == [(72, 85)]
    field.log.clear()
    assert srv.set_effect({"time": 40}, fx_type="delay")["set"] == {"speed": 40}, "speed sets the echo time, range its reach"
    assert field.ccs() == [(55, 40)]
    field.log.clear()
    for knobs, words in (({"feedback": 200}, "outside 0-127"), ({"feedback": -1}, "outside 0-127"), ({"1": 1, "lows": 2}, "already given"), ({"frequency": 1}, "say lows or highs"),
                         ({"shimmer": 1}, "is none of them")):
        with pytest.raises(ToolError, match=words):
            srv.set_effect(knobs, fx_type="nitro")
    assert field.ccs() == [], "a refused call turns nothing"


def test_a_knob_by_its_position_needs_no_effect_type(field):
    assert srv.set_effect({"1": 100, "4": 5}) == {**srv.set_effect({"1": 100, "4": 5}), "effect": None, "set": {"1": 100, "4": 5}}
    field.log.clear()
    srv.set_effect({"1": 100, "4": 5}); srv.set_master_effect({"2": 30})
    assert field.ccs() == [(54, 100), (57, 5), (71, 30)]
    for call in (srv.set_effect, srv.set_master_effect):
        with pytest.raises(ToolError, match="pass fx_type.*by position"):
            call({"feedback": 3})


def test_an_effect_from_a_later_firmware_is_turned_by_position(field):
    pf = P.silent_template()
    pf.meta.update({"type": "dna", "name": "new", "fx_type": "shimmer", "fx_active": True, "fx_params": [1000, 2000, 3000, 4000, 0, 0, 0, 0]})
    path = os.path.join(session.HOME, "field-backup", "2026-10-01-100000-disk", "synth", "user", "6.aif")
    os.makedirs(os.path.dirname(path)); P.write_preset(path, pf)
    assert srv.sounds("synth", 6)["effect"]["knobs"] == {"1": 1000, "2": 2000, "3": 3000, "4": 4000}
    out = srv.set_effect({"1": 100, "4": 5}, slot=6)
    assert out["effect"] == "shimmer" and out["set"] == {"1": 100, "4": 5} and field.ccs() == [(54, 100), (57, 5)]
    with pytest.raises(ToolError, match="does not know the effect 'shimmer', so 'mix' could be any knob: .* by position"):
        srv.set_effect({"mix": 5}, slot=6)


def test_a_saved_effect_is_shown_with_all_four_knobs_in_file_units(field):
    pf = P.silent_template()
    pf.meta.update({"type": "dna", "name": "drive", "fx_type": "nitro", "fx_active": True, "fx_params": [1000, 2000, 3000, 32767, 0, 0, 0, 0]})
    path = os.path.join(session.HOME, "field-backup", "2026-10-01-100000-disk", "synth", "user", "2.aif")
    os.makedirs(os.path.dirname(path))
    P.write_preset(path, pf)
    out = srv.sounds("synth", 2)["effect"]
    assert out["type"] == "nitro" and out["on"] is True and "0 to 32767" in out["units"] and "for the 0-127 of set_effect" in out["units"]
    assert out["knobs"] == {"frequency (lows)": 1000, "filter follow": 2000, "feedback": 3000, "frequency (highs)": 32767}
    assert srv.set_effect({"frequency (highs)": 64}, slot=2)["effect"] == "nitro", "the type comes from the slot's file"


def _hold(channel: int, note: int = 60, seconds: float = 5.0):
    """Hold one note on the loaded sound and return the steady part of the live pair, mono."""
    with Field(channel=channel) as f:
        with f.recorder() as rec:
            time.sleep(0.25); f.note_on(note, 100); time.sleep(seconds); f.note_off(note); time.sleep(0.5)
        r = rec.stop()
    assert r.live_pair, "no live audio from the Field"
    x = r.mono.astype(np.float64)
    return x[int(0.9 * r.samplerate): len(x) - int(0.6 * r.samplerate)], r.samplerate


def test_fazer_rate_table_is_monotonic_and_round_trips():
    ccs = [FX.fazer_rate_cc(hz) for hz in (0.15, 0.5, 1.0, 2.0, 4.0, 7.8, 20.0, 69.0)]
    assert ccs == sorted(ccs) and ccs[0] == 0 and ccs[-1] == 127
    assert FX.fazer_rate_cc(2.0) == 85 and FX.fazer_rate_cc(7.8) == 106 and FX.fazer_rate_cc(1000) == 127
    assert FX.fazer_rate_hz(85) == 2.0 and FX.fazer_rate_hz(106) == 7.8 and 0.6 < FX.fazer_rate_hz(64) < 0.7
    assert FX.EFFECTS["fazer"]["knobs"] == ["frequency", "feedback", "speed", "depth"]
    assert FX.knob_index("fazer", "rate") == FX.knob_index("fazer", "speed") == 2 and FX.knob_index("fazer", "mix") == FX.knob_index("fazer", "depth") == 3


@needs_field
def test_fazer_rate_in_hz_is_the_rate_the_field_sweeps_at(spare_slot):
    """The effect may have been switched off by hand with T3, which no MIDI message can undo: then it does not answer its depth
    knob, and the test skips."""
    slot = spare_slot
    fx = srv.sounds("synth", slot).get("effect", {})
    if fx.get("type") != "fazer":
        pytest.skip(f"synth slot {slot} does not hold a fazer preset (install one with author_synth_preset fx='fazer')")
    cfg = Config.load()
    srv.select_sound("synth", slot)
    srv.revert_sound()
    srv.set_parameters({"lfo2": 0})
    # does the effect respond at all? depth 0 versus depth 110 at a fast speed
    srv.set_effect({"frequency": 64, "feedback": 64, "speed": 106, "depth": 0}, fx_type="fazer", kind="synth", slot=slot)
    x, sr = _hold(cfg.midi_channel - 1, seconds=3.0)
    dry = modulation_rate(x, sr, C4)
    srv.set_effect({"depth": 110}, fx_type="fazer", kind="synth", slot=slot)
    x, sr = _hold(cfg.midi_channel - 1, seconds=3.0)
    wet = modulation_rate(x, sr, C4)
    print("depth 0:", dry, "depth 110:", wet)
    if not (wet["rate_hz"] and 6.0 <= wet["rate_hz"] <= 10.0):
        pytest.skip(f"the fazer on slot {slot} does not answer its depth knob (dry {dry}, wet {wet}); the effect is probably "
                    "toggled off on the device: " + srv.human_steps("toggle_effect"))
    for hz, lo, hi in ((2.0, 1.4, 2.8), (7.8, 6.0, 10.0)):
        out = srv.set_effect({"frequency": 64, "feedback": 64, "depth": 110, "rate_hz": hz}, fx_type="fazer", kind="synth", slot=slot)
        assert out["effect"] == "fazer" and out["set"]["speed"] == FX.fazer_rate_cc(hz) and abs(out["rate_hz"] - hz) < 0.3
        x, sr = _hold(cfg.midi_channel - 1)
        m = modulation_rate(x, sr, C4)
        print(f"asked {hz} Hz -> {out['set']} measured {m}")
        assert m["rate_hz"] is not None and lo <= m["rate_hz"] <= hi, m
    srv.set_effect({"depth": 0}, fx_type="fazer", kind="synth", slot=slot)
    x, sr = _hold(cfg.midi_channel - 1)
    m = modulation_rate(x, sr, C4)
    print("depth 0:", m)
    assert m["prominence"] < 40 and not (m["rate_hz"] and 6.0 <= m["rate_hz"] <= 10.0), m
