"""The optional choice backend (issue #17): `choice.ask`, the extraction gate, fact lifetimes
and the intimacy rung. Each falls back to its old behaviour without a usable answer."""
import asyncio
from datetime import datetime

import pytest

from muninn import choice, facts, relationship

NOW = datetime(2026, 11, 23, 15, 0)          # a Monday


def backend(answers):
    """A fake choose: `answers(text, question, labels)` -> the answer; records each call."""
    calls = []

    async def choose(text, question, labels):
        calls.append((text, question, dict(labels)))
        got = answers(text, question, labels)
        if isinstance(got, Exception):
            raise got
        return got
    choose.calls = calls
    return choose


def run(coro):
    return asyncio.run(coro)


# --- choice.ask ----------------------------------------------------------------------------

LABELS = {"yes": "it is", "no": "it isn't"}


@pytest.mark.parametrize("answer", [None, RuntimeError("down"), ("maybe", 0.9), ("yes", "high"),
                                    ("yes", 1.5), "yes"])
def test_no_usable_answer_reads_as_none(answer):
    assert run(choice.ask(backend(lambda *a: answer), "text", "q?", LABELS)) is None


def test_an_answer_comes_back_with_its_confidence():
    assert run(choice.ask(backend(lambda *a: ("no", 0.75)), "text", "q?", LABELS)) == ("no", 0.75)


def test_no_backend_or_no_text_asks_nothing():
    b = backend(lambda *a: ("yes", 1.0))
    assert run(choice.ask(None, "text", "q?", LABELS)) is None
    assert run(choice.ask(b, "   ", "q?", LABELS)) is None
    assert b.calls == []


def test_the_text_is_cut_to_what_one_question_reads():
    b = backend(lambda *a: ("yes", 1.0))
    run(choice.ask(b, "x" * 10_000, "q?", LABELS))
    assert len(b.calls[0][0]) == choice.TEXT_MAX_CHARS


# --- the extraction gate -------------------------------------------------------------------

TURNS = ["Play some jazz", "My sister Ana lives in Lisbon", "Good night", "Call me Eli from now on"]


def test_the_gate_drops_only_a_confident_nothing():
    said = {"Play some jazz": ("nothing", 0.95), "My sister Ana lives in Lisbon": ("fact", 0.97),
            "Good night": ("nothing", 0.6), "Call me Eli from now on": ("instruction", 0.99)}
    kept = run(facts.worth_reading(backend(lambda t, q, l: said[t]), TURNS))
    assert kept == ["My sister Ana lives in Lisbon", "Good night", "Call me Eli from now on"]


def test_the_gate_keeps_every_turn_without_an_answer():
    assert run(facts.worth_reading(None, TURNS)) == TURNS
    assert run(facts.worth_reading(backend(lambda *a: None), TURNS)) == TURNS
    assert run(facts.worth_reading(backend(lambda *a: RuntimeError("down")), TURNS)) == TURNS


def test_the_gate_reads_items_through_text_and_takes_the_apps_labels():
    class Msg:
        def __init__(self, content):
            self.content = content
    msgs = [Msg("hi"), Msg("I'm allergic to peanuts")]
    labels = {"keep": "worth remembering", "skip": "nothing to remember"}
    b = backend(lambda t, q, l: ("skip", 0.99) if t == "hi" else ("keep", 0.9))
    kept = run(facts.worth_reading(b, msgs, lambda m: m.content, labels=labels, nothing="skip"))
    assert [m.content for m in kept] == ["I'm allergic to peanuts"]
    assert b.calls[0][2] == labels


# --- fact lifetimes ------------------------------------------------------------------------

@pytest.mark.parametrize("text,until", [
    ("Brian's sister is visiting tomorrow", "2026-11-25"),
    ("Brian has the dentist today", "2026-11-24"),
    ("Brian flies to Lisbon on Thursday", "2026-11-27"),
    ("Brian's friends are coming next weekend", "2026-12-07"),
    ("Brian's exam is in three weeks", "2026-12-16"),
    ("Brian's friends Tom and Bill are visiting next month", "2027-01-01"),
    ("Brian's car is in the garage until the 28th", "2026-11-29"),
    ("Brian's car is in the garage until the 3rd", "2026-12-04"),
    ("Brian is away in March", "2027-04-02"),
    ("Brian is on a diet for a while", "2026-12-23"),
])
def test_end_dates_are_read_from_the_words(text, until):
    assert facts.expires_from(text, NOW).date().isoformat() == until


def test_the_backend_decides_the_kind():
    lasting = backend(lambda *a: ("lasting", 0.9))
    bound = backend(lambda *a: ("timebound", 0.9))
    unsure = backend(lambda *a: ("timebound", 0.5))
    assert run(facts.lifetime("Brian's sister is visiting tomorrow", lasting, NOW)) == ("", "")
    assert run(facts.lifetime("Brian's sister is visiting tomorrow", bound, NOW)) == ("timebound", "2026-11-25")
    assert run(facts.lifetime("Brian is on a diet for a while", bound, NOW)) == ("timebound", "2026-12-23")
    assert run(facts.lifetime("Brian's sister is visiting tomorrow", unsure, NOW)) == ("", "")
    assert lasting.calls[0][2] == facts.LIFETIME_LABELS


def test_without_an_answer_the_time_words_decide():
    for choose in (None, backend(lambda *a: None), backend(lambda *a: RuntimeError("down"))):
        assert run(facts.lifetime("Brian flies to Lisbon on Thursday", choose, NOW)) == ("timebound", "2026-11-27")
        assert run(facts.lifetime("Brian is left-handed", choose, NOW)) == ("", "")


# --- the intimacy rung ---------------------------------------------------------------------

class Generator:
    def __init__(self, answer="0"):
        self.answer, self.prompts = answer, []

    async def generate_answer(self, prompt, params):
        self.prompts.append(prompt)
        return self.answer


def rungs(touch, rung):
    """A backend that answers the touch question with `touch` and the rung with `rung`."""
    return backend(lambda t, q, l: touch if q == relationship.TOUCH_QUESTION else rung)


def test_no_touch_is_rung_0_whatever_rung_would_be_picked():
    b, k = rungs(("none", 0.8), ("5", 0.9)), Generator("6")
    assert run(relationship.classify_activity(k, "They argue about the map.", b)) == 0
    assert len(b.calls) == 1 and k.prompts == []          # the rung is never asked


def test_touch_then_the_rung_decides():
    b, k = rungs(("touch", 0.7), ("2", 0.6)), Generator("6")
    assert run(relationship.classify_activity(k, "They kiss.", b)) == 2
    assert k.prompts == []
    assert set(b.calls[1][2]) == {str(i) for i in range(1, 8)}      # rung 0 is the touch question's


@pytest.mark.parametrize("touch,rung", [(None, ("2", 0.9)), (("touch", 0.9), None),
                                        (RuntimeError("down"), ("2", 0.9))])
def test_without_both_answers_the_prompt_decides(touch, rung):
    k = Generator("4")
    assert run(relationship.classify_activity(k, "They kiss.", rungs(touch, rung))) == 4
    assert len(k.prompts) == 1


def test_without_a_backend_nothing_changes():
    k = Generator("3")
    assert run(relationship.classify_activity(k, "They kiss.")) == 3
    assert run(relationship.classify_activity(k, "   ", rungs(("touch", 1.0), ("7", 1.0)))) == 0
