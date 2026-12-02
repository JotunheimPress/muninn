"""muninn.checks: drop task talk, echoed rules and pasted transcript; keep real notes.

Drop cases are shapes models actually produced as memory.
Keep cases include story-app notes, which have headings and story words
that a careless rule would eat.
"""
from muninn.checks import clean_memory, is_task_talk, keep_facts

PROMPT = ("You maintain Mira's durable memory of Jonah across all their conversations.\n\n"
          "- Terse bullets, one line each. No preamble, no closing sentence, no headings.\n"
          "- If the new events change, resolve, or contradict an existing bullet, REPLACE that "
          "bullet. Never keep both versions; drop anything finished or no longer true.\n"
          "- No interpretation, no significance, no scene description, no small talk.")
TRANSCRIPT = ("Jonah: Next month we sail the Kestrel up to Orkney. Just you and me.\n"
              "Mira: *She laughs.* \"Then I'm learning proper knots this week.\"")

DROP = [
    "Here is the updated memory:",
    "Here's my updated memory:",
    "Here are Jonah's memories of Mira:",
    "Updated memory:",
    "# Updated Memory",
    "**Jonah's durable memory of Mira:**",
    "Memory:",
    "*I'll update Jonah's memory with Mira based on their conversation.*",
    "*Mira smiles warmly as she looks up from her book.*",
    "The existing memory already mentions she sometimes arrives late due to tide samples.",
    "I'll keep the memory under 10 bullets and avoid any interpretation.",
    "- I need to rewrite the memory to incorporate these new details",
    "Based on the conversation, I need to update the memory:",
    "Let me condense this.",
    "No new durable facts were established in this conversation.",
    "- Terse bullets, one line each. No preamble, no closing sentence, no headings.",
    "- If the new events change, resolve, or contradict an existing bullet, REPLACE that bullet. "
    "Never keep both versions; drop anything finished or no longer true.",
    "- Jonah: Next month we sail the Kestrel up to Orkney. Just you and me.",
]
KEEP = [
    "- Jonah plans to sail the Kestrel to Orkney next month with Mira.",
    "- Jonah is a cardiac nurse on the night ward.",
    "- Jonah: nurse, six years on the cardiac ward.",          # "Name:" note, not a pasted line
    "**Key events:**",
    "Items gained or lost:",
    "- No one followed them out of the drowned library.",
    "- Wren noticed the new lantern in the window.",
    "- Hesk lent Wren 30 gold; the debt is unpaid.",
    "- Tobin died at the ford; Wren buried him under the alder.",
    "- Unresolved: who broke the sword, and why the bell rang twice.",
    "- Mira's memory of her father's boat came up when Jonah mentioned the Kestrel.",
    "Where things stand: Wren is at the ford with Tobin's sword.",
]


def test_drops_task_talk_echoes_and_pasted_lines():
    for line in DROP:
        kept, dropped = clean_memory(line, transcript=TRANSCRIPT, prompt=PROMPT,
                                     speakers=["Mira", "Jonah"])
        assert dropped == [line], f"not dropped: {line!r}"
        assert kept == ""


def test_keeps_real_notes():
    text = "\n".join(KEEP)
    kept, dropped = clean_memory(text, transcript=TRANSCRIPT, prompt=PROMPT,
                                 speakers=["Mira", "Jonah"])
    assert dropped == [] and kept == text


def test_mixed_output_keeps_the_notes_in_order():
    text = ("Here is the updated memory:\n\n- Jonah is a nurse.\n"
            "*I'll keep it terse.*\n- Jonah has a cat named Pepper.\n"
            "Where things stand: Jonah is asleep.")
    kept, dropped = clean_memory(text, prompt=PROMPT)
    assert kept == "- Jonah is a nurse.\n- Jonah has a cat named Pepper.\nWhere things stand: Jonah is asleep."
    assert len(dropped) == 2


def test_first_person_story_keeps_first_person_notes():
    note = "- I promised Hesk I would return to the inn by midwinter."
    assert clean_memory(note)[1] == [note]                       # a companion chat: third person only
    assert clean_memory(note, first_person_ok=True) == (note, [])
    assert is_task_talk("Let me condense this.", first_person_ok=True)


def test_facts():
    facts = ["Jonah is allergic to shellfish.", "No new durable facts.", "NONE",
             "I'll list them as requested:", "Output: NONE", "Jonah has a sister named Nadia."]
    assert keep_facts(facts) == ["Jonah is allergic to shellfish.", "Jonah has a sister named Nadia."]
