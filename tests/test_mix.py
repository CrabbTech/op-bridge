"""How the tracks of a tape are compared: analysis.mix_table on what the software Field sends over its ten USB channels, and on a
tape of the real one where this computer has it."""
import glob
import os

import numpy as np
import pytest
import soundfile as sf

from op_bridge import analysis as an, server as srv
from op_bridge.device import usb_layout
from op_bridge.player import play_score
from op_bridge.score import Score
from tests.virtual_field import SR, VirtualField, connect

TAPE = glob.glob(os.path.expanduser("~/Music/op-bridge/sessions/neon-afterhours/backups/neon-three-track-check-*-all.wav"))
KICKS = [{"start": beat, "duration": 0.2, "pitch": 53, "velocity": 127} for beat in range(16)]
LOW_NOTE = [{"start": 0, "duration": 16, "pitch": "G1", "velocity": 127}]


def recorded(monkeypatch, field: VirtualField, notes: list[dict], kit: bool = False) -> np.ndarray:
    """All ten channels while `notes` are played beside what is on the field's tape."""
    connect(monkeypatch, srv, field)
    with field:
        field.select_drum_slot(1) if kit else field.select_synth_slot(1)
        return play_score(field, Score.model_validate({"tempo": 120, "notes": notes}), percussion=kit).recording.audio


def places(table: dict) -> set[tuple]:
    return {(s["band"], *s["tracks"]) for s in table["shared"]}


def test_parts_that_take_the_same_place_are_named_and_a_kick_beside_a_bass_is_not(monkeypatch):
    song = VirtualField(track=1, takes={2: (36, 0.5), 3: (60, 0.3), 4: (64, 0.3)})
    kicks = an.mix_table(recorded(monkeypatch, song, KICKS, kit=True), SR, usb_layout(10), 120)
    bass = {name: t["bands_dbfs"]["bass"] for name, t in kicks["tracks"].items()}
    assert abs(bass["track1"] - bass["track2"]) < 6 and ("bass", "track1", "track2") not in places(kicks), "as loud as the bass line down there, but soon over"
    assert {("low_mid", "track3", "track4"), ("mid", "track3", "track4")} <= places(kicks), kicks["shared"]
    assert kicks["bar_s"] == 2.0 and kicks["silent_tracks"] == kicks["buried"] == []
    for level, shares in ((0.5, True), (0.2, False)):           # about as loud in the bass band as a low note that is held, and 10 dB softer
        held = an.mix_table(recorded(monkeypatch, VirtualField(track=1, takes={2: (36, level)}), LOW_NOTE), SR, usb_layout(10), 120)
        assert (("bass", "track1", "track2") in places(held)) == shares and held["silent_tracks"] == ["track3", "track4"], held


def test_a_second_bass_is_named_too_when_it_comes_in_late_or_in_short_notes(monkeypatch):
    late = [{"start": 16, "duration": 16, "pitch": "G1", "velocity": 127}]
    short = [{"start": beat, "duration": 0.45, "pitch": "G1", "velocity": 127} for beat in range(16)]
    for notes in (late, short):
        table = an.mix_table(recorded(monkeypatch, VirtualField(track=1, takes={2: (36, 0.5)}), notes), SR, usb_layout(10), 120)
        assert ("bass", "track1", "track2") in places(table), (notes[0], table)


def test_a_soft_part_under_a_loud_one_is_buried_but_not_by_a_kick(monkeypatch):
    held, kicks = (an.mix_table(recorded(monkeypatch, VirtualField(track=1, takes={2: (36, 0.1)}), notes, kit), SR, usb_layout(10), 120)
                   for notes, kit in ((LOW_NOTE, False), (KICKS, True)))
    assert [(b["track"], b["under"], b["band"]) for b in held["buried"]] == [("track2", "track1", "bass")] and held["buried"][0]["by_db"] > 10, held["buried"]
    assert held["shared"] == [], "what is covered shares nothing"
    bass = {name: t["bands_dbfs"]["bass"] for name, t in kicks["tracks"].items()}
    assert bass["track1"] - bass["track2"] > 10 and kicks["buried"] == [], "between the kicks the bass line is there"


def test_the_answer_does_not_depend_on_the_volume_or_the_side(monkeypatch):
    """The faders decide how loud a tape comes in, so with a limit in dBFS the same song would have clashes in it or not."""
    audio = recorded(monkeypatch, VirtualField(track=1, pan=(1.0, 0.0), takes={2: (43, 0.5)}), LOW_NOTE)
    loud, soft = (an.mix_table(gain * audio, SR, usb_layout(10)) for gain in (1.0, 0.03))
    assert places(loud) == places(soft) and ("bass", "track1", "track2") in places(loud), (loud["shared"], soft["shared"])
    for track in loud["tracks"].values():
        together = 10 * np.log10(sum(10 ** (level / 10) for level in track["bands_dbfs"].values()))
        assert abs(together - track["rms_db"]) < 0.3, "its bands make up its level, on one side as on both"


def test_a_tenth_of_a_second_is_enough_to_tell_two_parts_apart(monkeypatch):
    """Under 4096 samples every band of every track once read -120 dB, and so any two tracks shared all six."""
    audio = recorded(monkeypatch, VirtualField(track=1, takes={2: (81, 0.3)}), LOW_NOTE)
    table = an.mix_table(audio[SR: SR + 4000], SR, usb_layout(10))
    assert table["shared"] == [] and [max(t["bands_dbfs"], key=t["bands_dbfs"].get) for t in table["tracks"].values()] == ["sub", "mid"], table


def test_the_main_mix_is_held_against_the_sum_of_the_tracks(monkeypatch):
    audio = recorded(monkeypatch, VirtualField(track=1, takes={2: (36, 0.2)}), LOW_NOTE)
    assert an.mix_table(audio, SR, usb_layout(10))["main"]["over_tracks_db"] == 3.5, "the software Field's main mix is 1.5 times the sum"
    louder = audio.copy()
    louder[:, :2] = np.clip(4 * louder[:, :2], -1, 1)
    main = an.mix_table(louder, SR, usb_layout(10))["main"]
    assert main["clipped"] > 0.01 and main["over_tracks_db"] > 10
    assert "main" not in an.mix_table(audio[:, 2:], SR, usb_layout(8)), "with eight channels the Field sends the tracks alone"


@pytest.mark.skipif(not TAPE, reason="not a tape of the owner's on this computer")
def test_a_tape_of_the_real_field():
    """Drums, a bass line and chords, recorded in September with the master bus doing nothing."""
    audio, sr = sf.read(TAPE[0], dtype="float32", always_2d=True)
    table = an.mix_table(audio, sr, usb_layout(audio.shape[1]), 104)
    assert abs(table["main"]["over_tracks_db"] - 3.5) <= 0.1 and table["main"]["clipped"] == 0 and table["silent_tracks"] == ["track4"]
    drums, bass, chords = (table["tracks"][f"track{n}"]["bands_dbfs"] for n in (1, 2, 3))
    assert abs(drums["sub"] - bass["sub"]) < 6 and abs(drums["bass"] - bass["bass"]) < 6 and max(chords, key=chords.get) == "mid"
    assert table["shared"] == table["buried"] == [], "a kick beside a bass line, and chords that keep out of their way"
