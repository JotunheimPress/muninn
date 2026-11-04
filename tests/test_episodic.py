"""muninn.names and muninn.episodic: finding characters, moments, notes, rendering."""
from muninn import episodic as E
from muninn import names
from muninn.models import Relationship


def test_names_whole_words_and_titles():
    pairs = [("a", "Al"), ("g", "Sir Gareth"), ("l", "Lord Ashcombe")]
    assert names.mentioned("I also rest by the Alder.", pairs) == []
    assert names.mentioned("Ashcombe sneers. Gareth nods. Al grins.", pairs) == ["l", "g", "a"]


def test_names_after_quotes_and_with_possessives():
    pairs = [("i", "Ivo"), ("m", "Mira")]
    assert names.mentioned("I lower my voice. 'Ivo. It was me.'", pairs) == ["i"]
    assert names.mentioned("Mira's hand tightens; \u2018Ivo\u2019 laughs.", pairs) == ["m", "i"]
    assert names.mentioned("Ivory and Miramar.", pairs) == []


def test_lines_about():
    text = "The hall is cold. Mira squeezes your hand. 'I'm here.' The fire spits."
    assert names.lines_about(text, "Mira") == "Mira squeezes your hand. 'I'm here.'"
    assert names.lines_about(text, "Hesk") == ""


def _rel(**kw):
    return Relationship(**{"affection": 30, "trust": 30, "tension": 20, **kw})


def test_strong_turns_and_milestones_become_moments_weak_ones_dont():
    mem = E.PersonMemory()
    before = E.axes(_rel())
    reply = "Mira squeezes your hand. 'I'm here, and I'm not leaving.'"
    assert E.record_moment(mem, before, _rel(affection=31), emotion="curiosity", said="hi",
                           reply=reply, name="Mira", at=3) is None
    m = E.record_moment(mem, before, _rel(affection=33.2, trust=33.7, tension=17.4),
                        emotion="caring", said="I'm scared.", reply=reply, name="Mira", at=4)
    assert m and m.shown.startswith("Mira squeezes your hand") and m.said == "I'm scared."
    assert E.record_moment(mem, before, _rel(affection=30.5), emotion="joy", said="", reply=reply,
                           name="Mira", at=5, milestone="friends")
    assert len(mem.moments) == 2


def test_moments_keep_the_strongest_and_milestones():
    mem = E.PersonMemory()
    for i in range(10):
        E.record_moment(mem, E.axes(_rel()), _rel(affection=30 + 6 + i), emotion="joy", said=str(i),
                        reply="Mira laughs.", name="Mira", at=i, milestone="first" if i == 0 else "")
    assert len(mem.moments) == E.MAX_MOMENTS
    assert mem.moments[0].milestone == "first"                       # kept despite being weakest
    assert [m.said for m in mem.moments[1:]] == ["5", "6", "7", "8", "9"]


def test_notes_dedupe_and_cap():
    mem = E.PersonMemory()
    assert E.add_notes(mem, ["Wren paid Hesk's debt.", "wren paid hesk's debt", ""]) == ["Wren paid Hesk's debt."]
    mem.notes[0].origin = "user"
    E.add_notes(mem, [f"Note {i}" for i in range(12)])
    assert len(mem.notes) == E.MAX_NOTES and mem.notes[0].origin == "user"   # curated kept
    assert mem.notes[-1].text == "Note 11"


def test_render_fits_the_budget_dropping_oldest_notes_first():
    mem = E.PersonMemory()
    E.add_notes(mem, ["Wren paid Hesk's salt debt", "Wren promised to return by midwinter",
                      "Wren lied about the stolen seal"])
    E.record_moment(mem, E.axes(_rel()), _rel(affection=40), emotion="gratitude",
                    said="Keep the change.", reply="Hesk stares at the coins.", name="Hesk", at=9)
    out = E.render(mem, "Hesk", "Wren")
    assert out.startswith("Hesk remembers about Wren: Wren paid Hesk's salt debt; ")
    assert 'A moment Hesk remembers: Wren: "Keep the change." — Hesk stares at the coins.' in out
    small = E.render(mem, "Hesk", "Wren", budget=150)
    assert len(small) <= 150 and "salt debt" not in small
    assert E.render(E.PersonMemory(), "Hesk", "Wren") == "" and E.render(None, "Hesk", "Wren") == ""


def test_non_auto_notes_outlast_extracted_ones():
    mem = E.PersonMemory()
    E.add_notes(mem, ["Wren completed the quest for Hesk"], origin="quest")
    E.add_notes(mem, [f"extracted {i}" for i in range(E.MAX_NOTES + 3)])
    assert mem.notes[0].text == "Wren completed the quest for Hesk" and mem.notes[0].origin == "quest"
    assert len(mem.notes) == E.MAX_NOTES


def test_role_titles():
    pairs = [("i", "Captain Imra"), ("a", "Lord Ashcombe"), ("g", "Sir Gareth"), ("h", "Magistrate Holt")]
    assert names.mentioned("The captain wrestles the wheel.", pairs) == ["i"]
    assert names.mentioned("The lord's guards close the doors.", pairs) == ["a"]
    assert names.mentioned("Holt frowns. The sir is late.", pairs) == ["h"]        # no "the sir"
    assert names.mentioned("Captain Imra and Gareth", pairs) == ["i", "g"]
    assert names.mentioned("I captain my own ship.", pairs) == []                  # needs "the"
