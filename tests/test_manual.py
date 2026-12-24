"""Reading the long references: the manual as the PDF extractor writes it (typeset letters, short lines, page marks) and the
device brief by section. The manual here is a made-up one, because Teenage Engineering's is not distributed."""
import re

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import knowledge, server as srv, session

PAGES = ["the box\nuser guide", "the ten e\ufb00ects colour a sound. the \ufb01rst\nof them is a \ufb01lter with a\nresonant peak. it\u2019s loud.",
         "tape\nthe tape has four tracks. hold shift\nand press play to loop. track 1 has a level.",
         "mixer\nset the level of every track, then the\nresonant \ufb01lter of the master bus. a \ufb01lter has a level.",
         "press rec and the armed tape gives a count in before it runs. T1 shows a graphic representa-\ntion of the tone. charge it by usb-c."]


@pytest.fixture
def manual(tmp_path, monkeypatch):
    """An installed copy without a checkout: the references are in OP_BRIDGE_HOME/reference."""
    monkeypatch.setattr(session, "HOME", str(tmp_path))
    monkeypatch.setattr(knowledge, "REFERENCE_DIR", str(tmp_path / "no-checkout"))
    folder = tmp_path / "reference"; folder.mkdir()
    file = folder / "op-1-field-user-guide-fw1.7.txt"
    file.write_text("".join(f"\n\n===== PAGE {n} =====\n{text}" for n, text in enumerate(PAGES, 1)), encoding="utf-8")
    return file


def test_a_phrase_is_found_across_lines_and_typeset_letters(manual):
    assert "[page 2]" in srv.search_manual("ten effects") and "[page 3]" not in srv.search_manual("ten effects")
    assert "the first of them is a filter" in srv.search_manual("First of them"), "shown as somebody would type it"
    assert "[page 3]" in srv.search_manual("hold shift and press play") and "[page 2]" in srv.search_manual("it's loud")
    both = srv.search_manual("resonant")
    assert "[page 2]" in both and "[page 4]" in both
    assert srv.search_manual("track").count("[page 3]") == 1, "tracks and track are in one passage"


def test_words_apart_find_their_page_when_no_page_has_the_phrase(manual):
    out = srv.search_manual("master filter")
    assert out.startswith("no page has 'master filter' as a phrase") and "[page 4]" in out and "[page 2]" not in out
    assert srv.search_manual("sidechain filter") == "no match for 'sidechain filter' in the manual"
    with pytest.raises(ToolError, match="a word or a phrase"):
        srv.search_manual("  ")


def test_hyphens_line_ends_and_short_words_do_not_hide_a_place(manual):
    for query in ("count-in", "count in", "Count In", "representation", "four-tracks", "usb c", "USB-C"):
        assert not srv.search_manual(query).startswith("no "), query
    assert srv.search_manual("T1 T2") == "no match for 'T1 T2' in the manual", "T1 alone is on the page"
    assert srv.search_manual("T12") == "no match for 'T12' in the manual"
    assert srv.search_manual("arm").startswith("[page 5]") and srv.search_manual("med").startswith("no match"), "armed starts with arm; med is only inside it"
    out = srv.search_manual("in T1")
    assert out.startswith("no page has 'in T1' as a phrase; these have 't1'") and "[page 5]" in out
    with pytest.raises(ToolError, match="a word or a phrase"):
        srv.search_manual("->")


def test_a_question_finds_the_pages_about_it(manual):
    """A page need not hold the words a question is made of, and the pages that say the rest most often come first."""
    for question, pages in (("how do I set the level of my track?", [4]), ("what is the resonant filter for", [4, 2]), ("can I charge it", [5]), ("where is the master bus", [4])):
        out = srv.search_manual(question)
        assert [int(n) for n in re.findall(r"\[page (\d+)\]", out)] == pages, (question, out)
    assert "[page 3]" in srv.search_manual("to the"), "a question of nothing but such words looks for them"


def test_long_guides_come_as_contents_then_by_section(manual):
    contents = srv.get_guide("manual")
    assert "2. the ten effects colour a sound" in contents and "4. mixer set the level" in contents
    assert srv.get_guide("manual", 3).startswith("tape\nthe tape has four tracks")
    brief = srv.get_guide("device")
    assert len(brief) < 3000 and "3. What the Field obeys over MIDI" in brief and 'get_guide("device", section=n)' in brief
    whole = knowledge.guide("device")
    sections = [srv.get_guide("device", n) for n in range(1, 25)]
    assert all(s in whole and s.startswith(f"## {n}. ") for n, s in enumerate(sections, 1)) and sum(map(len, sections)) > 0.95 * len(whole), "nothing is left out"
    with pytest.raises(ToolError, match="sections 1 to 24, not 40"):
        srv.get_guide("device", 40)
    assert srv.get_guide("score", 2) == srv.get_guide("score") == knowledge.guide("score"), "a short guide has no sections"


def test_without_a_manual_the_tools_say_how_to_add_one(manual):
    manual.unlink()
    assert srv.search_manual("tape") == srv.get_guide("manual") == srv.get_guide("manual", 3) == knowledge.MANUAL_MISSING
    assert srv.get_guide("midi") == knowledge.MIDI_MISSING
