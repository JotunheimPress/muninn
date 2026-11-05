"""muninn.consolidate: append-only folds and a review that only deletes."""
from muninn import consolidate as c


def test_bullets_strip_markers_and_keep_unmarked_lines():
    text = "- Priya is a marine biologist.\n\n• Gus is her tortoise.\n2) Plays cello\nHates heights"
    assert c.bullets(text) == ["Priya is a marine biologist.", "Gus is her tortoise.",
                               "Plays cello", "Hates heights"]
    assert c.render(["a", "b"]) == "- a\n- b"
    assert c.bullets("- **New bullets:**\n- ---\n- Gus is a tortoise") == ["Gus is a tortoise"]


def test_none_answers_are_recognised():
    for a in ("NONE", "- None.", "Nothing new", "no new bullets"):
        assert c.says_none(a), a
    assert not c.says_none("- Priya plays cello.\nNONE")
    assert not c.says_none("")


def test_append_keeps_existing_text_and_drops_restatements():
    old = ["Priya is a marine biologist.", "Gus is Priya's tortoise."]
    kept, added, evicted = c.append(old, ["Gus is Priya's tortoise.", "Priya plays cello."], cap=10)
    assert kept == old + ["Priya plays cello."]
    assert added == ["Priya plays cello."] and evicted == []


def test_append_evicts_oldest_over_cap():
    kept, added, evicted = c.append(["a1", "b2", "c3"], ["d4", "e5"], cap=4)
    assert kept == ["b2", "c3", "d4", "e5"] and evicted == ["a1"]


def test_parse_drops():
    assert c.parse_drops("3, 5", 6) == {2, 4}
    assert c.parse_drops("Drop: 2 and 7", 8) == {1, 6}
    assert c.parse_drops("2-3", 8) == {1, 2}
    assert c.parse_drops("NONE", 5) == set()
    assert c.parse_drops("9", 5) == set()             # out of range
    assert c.parse_drops("1, 2, 3, 4", 6) == set()     # more than half: a broken answer
    assert c.parse_drops("no idea", 5) == set()


def test_drop():
    assert c.drop(["a", "b", "c"], {1}) == (["a", "c"], ["b"])
