"""What the bridge turns on a sound stays turned on the Field and only a visit to its files shows it: until then the bridge keeps account of it, and can undo it."""
import pytest

from op_bridge import server as srv, session
from op_bridge.device import CC
from tests.virtual_field import VirtualField, connect, preset


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(d))
    return str(d)


def _turned(place="synth 3"):
    return srv.sounds()["slots"][place].get("turned_since")


def _field(monkeypatch, firmware):
    field = connect(monkeypatch, srv, VirtualField({"synth 3": preset("fm", "big bottom"), "synth 5": preset("pulse", "mystic")}, firmware=firmware))
    srv._read_slots(srv._cfg(), None, ["synth 3", "synth 5"])
    return field


def test_what_the_bridge_turned_is_shown_until_it_is_undone(home, monkeypatch):
    field = _field(monkeypatch, "1.7.6")
    srv.select_sound("synth", 3)
    assert _turned() is None
    srv.set_parameters({"engine1": 90, "octave": 127}); srv.set_parameters({"octave": 127, "fx2": 5})
    srv.play({"tempo": 170, "tail_seconds": 0.1, "notes": [{"start": 0, "duration": 1, "pitch": "C3"}], "cc": [{"param": "engine4", "points": [[0, 0], [1, 77]]}]}, record=False)
    srv.select_sound("synth", 5); srv.set_parameters({"engine1": 1})
    assert _turned() == "engine1 to 90, fx2 to 5, engine4 to 77", "also what a lane of a score left behind, and also while another sound is loaded"
    srv.select_sound("synth", 3)
    assert srv.revert_sound()["reverted"] and field.ccs()[-1] == (CC["reset"], 127)
    assert _turned() is None and _turned("synth 5") == "engine1 to 1", "the other sound keeps its own"
    srv.randomize_sound()
    assert _turned() == "everything, by randomizing it"
    srv.keep_sound("synth 3", "lucky")
    assert _turned() is None and srv.sounds()["slots"]["synth 3"]["sound"] == "lucky", "that is in what was read"


def test_an_older_field_is_not_sent_what_it_does_not_know(home, monkeypatch):
    field = _field(monkeypatch, "1.7.3")
    srv.select_sound("synth", 3); srv.set_parameters({"attack": 100})
    out = srv.revert_sound()
    assert not out["reverted"] and "1.7.3" in out["message"] and "hold shift and press the synth key" in out["message"]
    assert (CC["reset"], 127) not in field.ccs() and _turned() == "attack to 100"
