"""Notes that name someone the story never mentioned are dropped (companion#96 A4)."""
import asyncio

from muninn import rolling as R

STORY = ("Narration: Draconia Lucinda Malfoy watches from the Slytherin table. The American "
         "boy, Brian, talks with Hermione about muggle families and Ravenclaw.")
VOCAB = R.vocabulary([STORY, "Brian"])


def test_invented_names_are_found_real_ones_and_ordinary_words_are_not():
    assert R.ungrounded("- Draco Malfoy watches with disdain", VOCAB) == ["Draco"]
    assert R.ungrounded("- Hermione and Ron nod; Draco watches", VOCAB) == ["Ron", "Draco"]
    # The limit: one unknown name opening a sentence reads like any opening word.
    assert R.ungrounded("- Ron nods at Hermione", VOCAB) == []
    assert R.ungrounded("- Draconia Malfoy watches Brian", VOCAB) == []
    assert R.ungrounded("- Brian explains life in America to the Americans", VOCAB) == []
    assert R.ungrounded("- Hermione, a Muggle-born, listens", VOCAB) == []
    assert R.ungrounded("- Asks Brian about Ravenclaw", VOCAB) == []         # a verb opening it
    assert R.ungrounded("- Evening falls over the castle", VOCAB) == []      # an ordinary opener
    assert R.ungrounded("- Lucinda's cousin waits", VOCAB) == []             # possessive


def test_only_the_notes_naming_strangers_go():
    text = "- Draco Malfoy sneers\n- Brian sits with Hermione\nWhere things stand: Draco is near."
    kept, dropped = R.grounded_lines(text, VOCAB)
    assert kept == "- Brian sits with Hermione\nWhere things stand: Draco is near."
    assert dropped == ["- Draco Malfoy sneers"]


def _fold(answer, **kw):
    async def gen(prompt, params):
        return answer, False
    return asyncio.run(R.fold(gen, "- Brian arrived.\nWhere things stand: the hall.", STORY,
                              what="this campaign", who="Brian", **kw))


def test_a_pass_keeps_its_grounded_notes_and_says_what_it_dropped():
    r = _fold("- Draco Malfoy sneered at Brian\n- Draconia watched Brian\nWhere things stand: the hall.")
    assert r.summary.splitlines() == ["- Brian arrived.", "- Draconia watched Brian", "Where things stand: the hall."]
    assert r.ungrounded == ["- Draco Malfoy sneered at Brian"]


def test_names_the_app_knows_are_allowed():
    r = _fold("- Brian was sent here by Nimue\nWhere things stand: the hall.")
    assert "Nimue" not in r.summary
    r = _fold("- Brian was sent here by Nimue\nWhere things stand: the hall.", known=["Nimue"])
    assert "- Brian was sent here by Nimue" in r.summary


def test_a_condense_may_not_bring_in_new_names():
    notes = [f"- Note {i}: Brian and Hermione talked about the castle and Ravenclaw at length" for i in range(30)]
    summary = "\n".join(notes) + "\nWhere things stand: hall."
    answers = ["- Brian ate.\nWhere things stand: hall.", "- Draco Malfoy watched Brian and Hermione all evening"]

    async def gen(prompt, params):
        return answers.pop(0), False
    r = asyncio.run(R.fold(gen, summary, STORY, what="this campaign", who="Brian", budget_tokens=400))
    assert not r.condensed and r.refused == ["condense: named people the notes don't"]


def test_adjectives_made_from_known_names_are_known():
    vocab = R.vocabulary(["They sailed from Avalon past Rome, Europe, Paris and Japan."])
    for word in ("Avalonian", "Roman", "European", "Parisian", "Japanese"):
        assert R.ungrounded(f"She knew the {word} ways.", vocab) == [], word
    assert R.ungrounded("She knew the Draconian ways.", R.vocabulary(["Draco waits."])) == ["Draconian"]


def test_an_irregular_verb_opening_a_note_is_not_a_name():
    vocab = R.vocabulary(["Brian Merlin Avalen", "Hermione waits in the common room."])
    assert R.ungrounded("- Saw Brian Merlin Avalen talking with Hermione", vocab) == []
    assert R.ungrounded("- Met Brian and Hermione at the gate.", vocab) == []
    assert R.ungrounded("- Draco Malfoy met Brian.", vocab) == ["Draco", "Malfoy"]
