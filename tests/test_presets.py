"""Preset files: what the bridge writes must be what the Field reads. Uses the files a real Field wrote when they are present."""
import glob
import os
import struct

import pytest

from op_bridge import authoring as AU, library as LB, presets as P
from tests.virtual_field import preset

BACKUPS = os.path.expanduser("~/Music/op-bridge/field-backup")
BACKUP = os.path.join(BACKUPS, "2026-09-26-disk")
needs_backup = pytest.mark.skipif(not os.path.isdir(BACKUP), reason="no files of a real Field on this computer")


def _chunks(path):
    data = open(path, "rb").read()
    out, pos = {}, 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack(">I", data[pos + 4:pos + 8])[0]
        out[cid] = data[pos + 8:pos + 8 + size]
        pos += 8 + size + (size & 1)
    return data[8:12], out


@needs_backup
def test_a_sound_made_from_the_fields_file_keeps_its_layout(tmp_path):
    src, out = os.path.join(BACKUP, "synth/user/6.aif"), str(tmp_path / "6.aif")
    made, _ = AU.compose_synth_preset(P.read_preset(src), "opb volt", knobs=[0.5, 0.1, 0.5, 0.2])
    P.write_preset(out, made)
    (f1, c1), (f2, c2) = _chunks(src), _chunks(out)
    assert f1 == f2 == b"AIFC" and c1[b"COMM"] == c2[b"COMM"] and c1[b"SSND"] == c2[b"SSND"] and list(c1) == list(c2)
    assert c2[b"APPL"].startswith(b'op-1{"adsr":') and c2[b"APPL"].rstrip(b" ").endswith(b"}\n") and len(c2[b"APPL"]) % 2 == 0


@needs_backup
def test_every_preset_the_field_wrote_lies_within_the_measured_ranges():
    """The ranges were measured once, on one Field: a file of it that lies outside would prove them wrong."""
    seen = 0
    for path in glob.glob(f"{BACKUPS}/*/synth/**/*.aif", recursive=True):
        m = P.read_preset(path).meta
        if "-installed" in path or m["type"] == "sampler":
            continue
        seen += 1
        for values, ranges in ((m["knobs"], P.RANGES["synth"][m["type"]]), (m["fx_params"], P.RANGES["fx"][m["fx_type"]]), (m["lfo_params"], P.RANGES["lfo"][m["lfo_type"]]), (m["adsr"], P.ENVELOPE_RANGES)):
            assert all(lo <= v <= hi for v, (lo, hi) in zip(values, ranges)), (path, values, ranges)
    assert seen > 50


@needs_backup
def test_the_first_part_of_every_file_of_the_field_tells_which_sound_it_is():
    """What a slot holds is told by the first part of its file, however long the settings of a real preset are."""
    seen = 0
    for path in glob.glob(f"{BACKUPS}/*/**/*.aif", recursive=True):
        data = open(path, "rb").read()
        whole, kind = P.parse_preset(data), "drum" if "/drum/" in path else "synth"
        first = P.parse_preset(data[:LB.HEAD["drum" if whole.engine in LB.SAMPLED else kind]], cut=True)
        assert P.parse_preset(data[:LB.HEAD["synth"]], cut=True).meta == whole.meta == first.meta and LB.head_key(first) == LB.head_key(whole), path
        seen += 1
    assert seen > 100


def test_the_first_part_of_a_file_tells_its_settings_and_a_file_cut_short_is_no_preset():
    for sound in (preset("fm", "big bottom"), preset("drum", "cherry")):
        data = P.preset_bytes(sound)
        assert P.parse_preset(data[:6000], cut=True).meta == P.parse_preset(data).meta == sound.meta
        with pytest.raises(ValueError, match="cut short"):
            P.parse_preset(data[:-100])
    for wrong in (b"", b"RIFF1234WAVE", b"FORM\0\0\0\4AIFF"):
        with pytest.raises(ValueError):
            P.parse_preset(wrong)
