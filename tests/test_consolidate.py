"""muninn.consolidate: append-only folds and a review that only deletes."""
from muninn import consolidate as c


def test_bullets_strip_markers_and_keep_unmarked_lines():
    text = "- Priya is a marine biologist.\n\n• Gus is her tortoise.\n2) Plays cello\nHates heights"
    assert c.bullets(text) == ["Priya is a marine biologist.", "Gus is her tortoise.",
                               "Plays cello", "Hates heights"]
    assert c.render(["a", "b"]) == "- a\n- b"
    assert c.bullets("- **New bullets:**\n- ---\n- Gus is a tortoise") == ["Gus is a tortoise"]


def test_junk_lines_are_not_notes():
    # Each one stored by a fold pass on a companion-app eval.
    junk = [
        "</assinking>",
        "These are all new facts not previously in the memory.",
        "Priya has explicitly stated facts about herself that remain true:",
        "Here are the Priya's statements about herself and her life that stay true:",
        "The new events contain important information that needs to be added to the memory:",
        "These are all explicit statements or decisions that remain true after the conversation "
        "ends. Nothing needs to be inferred or interpreted.",
        'Mira: "Do you have any pets?"',
        'Priya: *she grins* "Oh absolutely."',
        "Priya mentioned she's a marine biologist and has a tortoise named Gus who is 41 years "
        "old and was her grandmother's. These are facts about her life that remain true. However, "
        "she didn't say anything about herself or her life that creates a decision or promise.",
    ]
    for j in junk:
        assert not c.is_note(j), j
    keep = ["Priya is a marine biologist who studies tide samples",
            "Gus was Priya's grandmother's tortoise",
            "The Orkney trip is off.",
            "Jonah's mother broke her hip; he will be at the hospital for weeks",
            "Priya's mother is called Anjali",
            "Jonah teaches Mira knots: the bowline first"]
    for k in keep:
        assert c.is_note(k), k
    kept, dropped = c.notes("- Priya plays cello\n- </assthink>")
    assert kept == ["Priya plays cello"] and dropped == ["</assthink>"]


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
    assert c.parse_drops("DELETE: 2 and 7", 8) == {1, 6}
    # Reasoning names the bullet to keep too; only the last DELETE line counts.
    reasoned = ("1. Jonah plans to sail to Orkney on the fourteenth\n5. Jonah has cancelled the trip.\n\n"
                "Bullet #1 should be deleted because bullet #5 says the trip was cancelled.\n"
                "DELETE: 1")
    assert c.parse_drops(reasoned, 7) == {0}
    assert c.parse_drops("Bullet 1 is stale because bullet 5 cancels it.", 7) == set()  # no answer line
    assert c.parse_drops("DELETE: 1\nOn reflection:\nDELETE: NONE", 7) == set()      # the last one wins
    assert c.parse_drops("2-3", 8) == {1, 2}
    assert c.parse_drops("NONE", 5) == set()
    assert c.parse_drops("9", 5) == set()             # out of range
    assert c.parse_drops("1, 2, 3, 4", 6) == set()     # more than half: a broken answer
    assert c.parse_drops("no idea", 5) == set()


def test_drop():
    assert c.drop(["a", "b", "c"], {1}) == (["a", "c"], ["b"])
