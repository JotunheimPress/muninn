"""The rolling summary's stand line survives the token cap."""
import asyncio

from muninn import summary as S

NOTES = "- Jonah finished a night shift.\n- Mira made tea."


def test_complete_pass_keeps_its_stand_line_last():
    notes, stand = S.finish(NOTES + "\nWhere things stand: Jonah is asleep on the sofa.", False)
    assert notes == NOTES and stand == "Jonah is asleep on the sofa."
    assert S.join(notes, stand).splitlines()[-1] == "Where things stand: Jonah is asleep on the sofa."


def test_cut_off_pass_drops_the_half_line_and_has_no_stand():
    notes, stand = S.finish(NOTES + "\n- They talked about the Orkney tr", True)
    assert notes == NOTES and stand is None


def test_cut_off_stand_line_counts_as_missing():
    notes, stand = S.finish(NOTES + "\nWhere things stand: Jonah is asleep on th", True)
    assert notes == NOTES and stand is None


def test_cut_exactly_at_a_line_end_keeps_the_line():
    notes, stand = S.finish(NOTES + "\nWhere things stand: Jonah sleeps.", True)
    assert stand == "Jonah sleeps."


def test_only_the_newest_stand_line_survives_and_formats_are_read():
    text = ("**Where things stand:** at the harbour.\n" + NOTES +
            "\n- Where things stand - back home, Mira is reading.\n__Where things stand:__")
    notes, stand = S.finish(text, False)
    assert notes == NOTES and stand == "back home, Mira is reading."


def test_join_without_stand_or_notes():
    assert S.join(NOTES, None) == NOTES
    assert S.join("", "Jonah sleeps.") == "Where things stand: Jonah sleeps."


def test_stand_line_prompt_reads_the_tail_and_names_who():
    p = S.stand_line_prompt("x" * 5000 + "\nEli: we're home now", "Mira and Eli")
    assert "Eli: we're home now" in p and "Mira and Eli are" in p and len(p) < 3000
    assert "Wren is" in S.stand_line_prompt("Narrator: rain.", "Wren")


def _repair(answer):
    async def gen(prompt, params):
        assert params["max_length"] == S.STAND_MAX_TOKENS
        if isinstance(answer, Exception):
            raise answer
        return answer
    return asyncio.run(S.repair_stand(gen, "Eli: home", "Mira and Eli"))


def test_repair_reads_the_line_or_a_bare_sentence_and_fails_soft():
    assert _repair("Where things stand: home, by the fire.") == "home, by the fire."
    assert _repair("Mira and Eli are home, by the fire.") == "Mira and Eli are home, by the fire."
    assert _repair("I think the line should be about home.") is None
    assert _repair("") is None
    assert _repair(RuntimeError("down")) is None
