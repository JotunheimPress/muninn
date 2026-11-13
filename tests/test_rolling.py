"""The rolling summary appends, condenses only the oldest notes, and refuses bad passes."""
import asyncio

from muninn import rolling as R

STORY = ("*Narration:* The Great Hall returns to its dinner hum.\n\n"
         "[Draconia Lucinda Malfoy] Draconia remains standing at the Slytherin table.\n\n"
         "[Draconia Lucinda Malfoy] \"Avalon,\" she murmurs.\n\n"
         "[Brian] I stand and walk over.\nWhere things stand: Brian is in the Great Hall.")


class Model:
    """Answers each kind of pass from a queue; records the prompts."""
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    async def __call__(self, prompt, params):
        self.prompts.append((prompt, params))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a if isinstance(a, tuple) else (a, False)


def _fold(model, summary="", transcript="Narration: Wren lands at the pier.", **kw):
    kw.setdefault("budget_tokens", 1600)
    return asyncio.run(R.fold(model, summary, transcript, what="this campaign", who="Wren",
                              speakers=["Wren"], **kw))


def test_story_shaped_text_is_told_from_notes():
    assert R.is_story(STORY, ["Brian"])
    assert R.is_story("Wren: I smile.\nNarration: [Mara] Mara nods.", ["Wren"])
    assert not R.is_story("- Wren arrived\n- Mara said \"Avalon\" quietly\nWhere things stand: pier.", ["Wren"])
    assert not R.is_story("# Memory\n## Events\n1. Wren arrived", ["Wren"])
    assert not R.is_story("", ["Wren"])


def test_a_pass_appends_new_notes_and_replaces_the_stand_line():
    old = "- Wren arrived by ferry\nWhere things stand: Wren is on the ferry."
    m = Model("- Mara warned Wren about the tide\n- Wren arrived by ferry\n"
              "Where things stand: Wren is on the pier with Mara.")
    r = _fold(m, old)
    assert r.summary == ("- Wren arrived by ferry\n- Mara warned Wren about the tide\n"
                         "Where things stand: Wren is on the pier with Mara.")
    prompt, params = m.prompts[0]
    assert "Notes so far:\n- Wren arrived by ferry\n\nNew events:" in prompt
    assert "Write notes for the NEW events only" in prompt and params["max_length"] == R.PASS_MAX_TOKENS


def test_bullets_are_made_uniform():
    r = _fold(Model("1. Wren paid the toll\n* Mara laughed\n• Tom left\nWhere things stand: pier."))
    assert r.summary.splitlines()[:3] == ["- Wren paid the toll", "- Mara laughed", "- Tom left"]


def test_a_story_pass_changes_nothing():
    r = _fold(Model(STORY.replace("Brian", "Wren")), "- Wren arrived\nWhere things stand: ferry.")
    assert r.summary is None and r.refused == ["story, not notes"]


def test_an_empty_or_failed_pass_changes_nothing():
    assert _fold(Model("   ")).summary is None
    r = _fold(Model(RuntimeError("down")))
    assert r.summary is None and r.refused[0].startswith("failed")


def test_a_missing_stand_line_is_repaired_or_the_old_one_kept():
    async def repair(prompt, params):
        return "Where things stand: Wren is at the inn."
    r = _fold(Model("- Wren took a room"), "- Wren arrived\nWhere things stand: ferry.", repair=repair)
    assert r.summary.endswith("Where things stand: Wren is at the inn.")
    r = _fold(Model("- Wren took a room"), "- Wren arrived\nWhere things stand: ferry.")
    assert r.summary.endswith("Where things stand: ferry.")


def _long_notes(n):
    return [f"- Note {i}: Wren and Mara spent the evening talking about the lantern number {i}" for i in range(n)]


def test_over_budget_the_oldest_notes_are_condensed_and_the_newest_kept():
    notes = _long_notes(30)                      # ~ 22 tokens each, 660 in all
    summary = "\n".join(notes) + "\nWhere things stand: the pier."
    m = Model("- Note 30: Wren bought rope\nWhere things stand: the shop.",
              "- Wren and Mara talked about the lanterns for many evenings\n- Mara owes the sea")
    r = _fold(m, summary, budget_tokens=400)
    assert r.condensed
    lines = r.summary.splitlines()
    assert lines[:2] == ["- Wren and Mara talked about the lanterns for many evenings", "- Mara owes the sea"]
    assert lines[-2:] == ["- Note 30: Wren bought rope", "Where things stand: the shop."]
    kept = [l for l in lines if l.startswith("- Note")][:-1]
    assert kept == notes[len(notes) - len(kept):]                 # the newest old notes, untouched
    assert R.tokens("\n".join(lines[2:-1])) <= 400 * R.KEEP_SHARE + 25
    condense_prompt = m.prompts[1][0]
    assert "- Note 0:" in condense_prompt and "- Note 30:" not in condense_prompt


def test_a_bad_condense_keeps_the_notes_uncondensed():
    summary = "\n".join(_long_notes(30)) + "\nWhere things stand: the pier."
    r = _fold(Model("- Note 30: Wren bought rope\nWhere things stand: the shop.", STORY), summary,
              budget_tokens=400)
    assert not r.condensed and r.refused == ["condense: story, not notes"]
    assert "- Note 0:" in r.summary and "- Note 30: Wren bought rope" in r.summary


def test_a_condense_that_isnt_shorter_is_refused():
    notes = _long_notes(30)
    summary = "\n".join(notes) + "\nWhere things stand: the pier."
    r = _fold(Model("- Note 30: x\nWhere things stand: y.", "\n".join(notes)), summary, budget_tokens=400)
    assert not r.condensed and r.refused == ["condense: not shorter"]
