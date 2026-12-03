"""Reinforcement and the name veto on dedupe."""
import random

import pytest

from golden_cases import FakeEmbedder
from muninn import consolidate as c
from muninn import embeddings, facts, reinforce
from muninn import episodic as E

TODAY = "2026-11-06"


@pytest.fixture
def fake_embedder(monkeypatch):
    monkeypatch.setattr(embeddings, "available", FakeEmbedder.available)
    monkeypatch.setattr(embeddings, "encode", FakeEmbedder.encode)


# --- reinforce -----------------------------------------------------------------------------

def test_seen_add_is_once_a_day_and_capped():
    s = reinforce.seen_add([], TODAY)
    assert s == [TODAY] and reinforce.seen_add(s, TODAY) == s
    many = [f"2026-10-{d:02d}" for d in range(1, 21)]
    out = reinforce.seen_add(many, TODAY)
    assert len(out) == reinforce.MAX_SEEN and out[-1] == TODAY and out[0] == "2026-10-12"


def test_strength_repeats_beat_recency():
    old_but_repeated = reinforce.strength("2026-09-07", ["2026-10-27", "2026-11-04"], TODAY)
    new_once = reinforce.strength("2026-11-01", [], TODAY)
    assert old_but_repeated > new_once
    # unreinforced, strength falls with age
    assert reinforce.strength("2026-11-05", [], TODAY) > reinforce.strength("2026-10-01", [], TODAY)
    # a sighting on the creation day adds nothing; garbage doesn't raise
    assert reinforce.strength("2026-11-01", ["2026-11-01"], TODAY) == reinforce.strength("2026-11-01", [], TODAY)
    assert reinforce.strength("not a date", ["also not"], TODAY) > 0


def _items(n, curated=()):
    return [{"t": f"n{i}", "created": f"2026-10-{i + 1:02d}", "seen": [], "cur": i in curated}
            for i in range(n)]


def _evict(items, cap):
    return reinforce.evict(items, cap, created=lambda x: x["created"], seen=lambda x: x["seen"],
                           curated=lambda x: x["cur"], today=TODAY)


def test_evict_unreinforced_is_oldest_first_and_spares_curated():
    kept, gone = _evict(_items(10, curated={0}), 7)
    assert [x["t"] for x in gone] == ["n1", "n2", "n3"]
    assert [x["t"] for x in kept] == ["n0"] + [f"n{i}" for i in range(4, 10)]   # order kept


def test_evict_keeps_a_reinforced_old_item_and_protects_the_newest():
    items = _items(10)
    items[0]["seen"] = ["2026-11-01", "2026-11-05"]
    kept, gone = _evict(items, 7)
    assert "n0" in [x["t"] for x in kept] and [x["t"] for x in gone] == ["n1", "n2", "n3"]
    # the newest quarter is never evicted for weakness, even when it is all that's auto
    items = _items(8, curated=set(range(5)))
    kept, gone = _evict(items, 6)
    assert [x["t"] for x in gone] == ["n5", "n6"]


def test_evict_falls_back_to_curated_only_when_no_auto_left():
    kept, gone = _evict(_items(5, curated=set(range(5))), 3)
    assert [x["t"] for x in gone] == ["n0", "n1"]


# --- the name veto --------------------------------------------------------------------------

STORE = ["Eli's brother Tom lives in Leeds", "She calls Bill on Sundays"]


@pytest.mark.parametrize("a,b", [
    ("Tom is her brother", "Bill is her brother"),
    ("Eli plans a trip to Lisbon", "Eli plans a trip to Porto"),
    ("Mira moved to the city in 2024", "Mira moved to the city in 2025"),
    ("Wren owes Hesk's guild money", "Wren owes Imra's guild money"),
])
def test_veto_fires_on_a_substituted_name_place_or_number(a, b):
    assert facts.veto(a, b, STORE) and facts.veto(b, a, STORE)


@pytest.mark.parametrize("a,b", [
    ("Eli owns a dog named Biscuit", "Eli has a dog called Biscuit"),
    ("Nadia works as a paramedic in Leeds", "Nadia is a paramedic in Leeds"),
    ("Plans a trip to Lisbon", "Planned a trip to Lisbon"),
    ("Eli has a dog", "Eli has a dog named Biscuit"),           # added detail, not a swap
    ("She is a nurse", "The woman is a nurse"),
    ("Eli's sister is Ana", "Ana is Eli’s sister"),
    # what the capitalisation-only veto got wrong on the Rocinante eval stores
    ("Possibly investigate Gull Rock together", "They'll investigate Gull Rock together"),
    ("Dawn. The docks are grey.", "Morning. Docks are grey."),
    ("Jonah has owned the Kestrel for eight years.", "The Kestrel has been owned for 8 years."),
    ("Old Bess is a fortune-teller who warns about the rail bridge",
     "They meet a fortune teller named Bess who warns about the old rail bridge"),
])
def test_veto_leaves_rewordings_alone(a, b):
    assert not facts.veto(a, b)


def test_a_sentence_opener_is_a_name_only_once_the_store_shows_it_as_one():
    assert not facts.veto("Tom is her brother", "Bill is her brother")       # could be any openers
    assert facts.veto("Tom is her brother", "Bill is her brother", STORE)
    assert facts.known_names(["Tom met Bill.", "the bill came"]) == set()   # "bill" seen lowercase


def test_match_reports_the_repeated_item_and_the_veto_keeps_swaps(fake_embedder):
    existing = ["Tom is her brother", "Eli owns a dog named Biscuit", "She sees Tom and Bill on Sundays"]
    got = facts.match_facts(["Bill is her brother", "Eli owns a dog named Biscuit.",
                             "eli owns the dog named biscuit", "Bill is her brother"],
                            existing, threshold=0.6)
    assert [(m.index, m.repeat, m.new) for m in got] == [
        (None, False, True),        # vetoed against Tom: a new fact
        (1, False, False),          # exact after normalising
        (1, False, False),          # embedding reword of item 1
        (None, True, False),        # repeats the first candidate
    ]
    assert facts.dedupe_facts([g.text for g in got], existing, 0.6) == ["Bill is her brother"]


def test_without_embedder_lexical_is_off_unless_asked(monkeypatch):
    monkeypatch.setattr(embeddings, "available", lambda: False)   # even where the model is installed
    existing = ["Eli owns a dog named Biscuit"]
    reword = "Eli owns the dog called Biscuit"
    assert facts.dedupe_facts([reword], existing) == [reword]               # unchanged default
    assert facts.dedupe_facts([reword], existing, lexical=0.5) == []
    store = existing + ["Biscuit sleeps on Eli's bed, not Mira's"]          # shows both as names
    assert facts.lexical_sim("Mira owns a dog named Biscuit", existing[0], store) > 0.5
    assert facts.dedupe_facts(["Mira owns a dog named Biscuit"], store, lexical=0.5) == [
        "Mira owns a dog named Biscuit"]                                    # name veto still applies


# --- callers ---------------------------------------------------------------------------------

def test_episodic_restated_note_is_reinforced_and_outlasts_newer_ones():
    mem = E.PersonMemory()
    E.add_notes(mem, ["Wren paid Hesk's debt"], today="2026-10-01")
    for n in mem.notes:
        n.created_at = "2026-10-01T10:00:00"
    E.add_notes(mem, ["wren paid hesk's debt"], today="2026-11-04")
    assert mem.notes[0].seen == ["2026-11-04"]
    for i in range(E.MAX_NOTES):
        E.add_notes(mem, [f"Note {i}"], today=TODAY)
    assert mem.notes[0].text == "Wren paid Hesk's debt" and len(mem.notes) == E.MAX_NOTES


def test_append_items_matches_append_until_something_repeats():
    rng = random.Random(7)
    for _ in range(30):
        n = rng.randint(0, 20)
        old = [f"Fact number {i} about Eli" for i in range(n)]
        new = [f"Fact number {i} about Eli" for i in range(rng.randint(0, 25), rng.randint(25, 40))]
        cap = rng.randint(1, 30)
        kept, added, evicted = c.append(old, new, cap)
        items = [c.Bullet(text=t, created_at=TODAY) for t in old]
        k2, a2, e2, again = c.append_items(items, new, cap, today=TODAY)
        assert [b.text for b in k2] == kept and a2 == added and [b.text for b in e2] == evicted
        assert again == []


def test_append_items_reinforces_and_sync_keeps_dates():
    items = [c.Bullet(text="Priya plays cello", created_at="2026-09-01"),
             c.Bullet(text="Gus is her tortoise", created_at="2026-10-01")]
    kept, added, gone, again = c.append_items(items, ["Priya plays cello", "Priya hates heights"],
                                              cap=2, today=TODAY)
    assert again == ["Priya plays cello"] and added == ["Priya hates heights"]
    assert [b.text for b in gone] == ["Gus is her tortoise"]                 # weaker than the repeat
    edited = c.render([b.text for b in kept]) + "\n- Typed by hand"
    synced = c.sync(edited, kept, today=TODAY)
    assert synced[0].seen == [TODAY] and synced[0].created_at == "2026-09-01"
    assert synced[-1].text == "Typed by hand" and synced[-1].created_at == TODAY


def test_a_restatement_on_the_creation_day_is_not_a_sighting():
    assert reinforce.seen_add([], TODAY, created=TODAY + "T09:30:00") == []
    assert reinforce.seen_add([], TODAY, created="2026-11-01") == [TODAY]
