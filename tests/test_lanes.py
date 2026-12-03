"""Memory lanes (issue #21): walls, one-hop bridges, the bridged block, bridge suggestions,
and promotion candidates. A fake embedder makes topics, not wording, decide similarity."""
import asyncio

import numpy as np
import pytest

from muninn import embeddings, facts, lanes, recall
from muninn.lanes import Bridge, LaneView

TOPICS = ["raven", "ferry", "lantern", "tide", "debt", "vault", "sister", "harbour",
          "oven", "flour", "tax", "visa"]


def _vec(text):
    v = np.array([1.0 if t in text.lower() else 0.0 for t in TOPICS] + [0.3], dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def fake_embedder(monkeypatch):
    monkeypatch.setattr(embeddings, "available", lambda: True)
    monkeypatch.setattr(embeddings, "encode",
                        lambda texts, is_query=False: np.stack([_vec(t) for t in texts]))


# --- bridges -------------------------------------------------------------------------------

def test_reach_is_one_hop_and_two_way_by_default():
    bridges = [Bridge("a", "b"), Bridge("b", "c")]
    assert lanes.reach("a", bridges) == ["b"]                     # not c: one hop
    assert lanes.reach("b", bridges) == ["a", "c"]
    assert lanes.reach("c", bridges) == ["b"]
    assert lanes.reach("x", bridges) == []                        # walled


def test_a_one_way_bridge_reads_only_from_the_reader_side():
    bridges = [Bridge("task", "reference", two_way=False)]
    assert lanes.reach("task", bridges) == ["reference"]
    assert lanes.reach("reference", bridges) == []


def test_reach_ignores_self_links_and_duplicates():
    assert lanes.reach("a", [Bridge("a", "a"), Bridge("a", "b"), Bridge("b", "a")]) == ["b"]


def test_a_fork_is_a_new_lane_plus_a_bridge():
    bridges = [Bridge("fork", "parent")]
    assert lanes.reach("fork", bridges) == ["parent"] and lanes.reach("parent", bridges) == ["fork"]


# --- walls in recall -----------------------------------------------------------------------

def test_where_admits_own_and_bridged_lanes_only():
    ok = lanes.where("a", ["b"])
    assert ok({"lane": "a"}) and ok({"lane": "b"})
    assert not ok({"lane": "c"})                                  # walled
    assert not ok({"text": "untagged"})                           # no lane: never read


def test_where_with_a_witness():
    ok = lanes.where("scene", witness="mira")
    assert ok({"lane": "scene", "witnesses": ["mira", "eli"]})
    assert not ok({"lane": "scene", "witnesses": ["eli"]})        # she wasn't there
    assert ok({"lane": "scene"})                                  # no witnesses: lane-wide
    assert not ok({"lane": "scene", "witnesses": 7})              # malformed: not seen


def _three_lanes(tmp_path):
    path = tmp_path / "l.vec.npz"
    entries = (
        [{"text": f"The {t} came up in the tavern", "kind": "turn", "lane": "tavern"} for t in TOPICS[:4]]
        + [{"text": f"The {t} came up at the harbour", "kind": "turn", "lane": "harbour"} for t in TOPICS[2:6]]
        + [{"text": f"The {t} came up somewhere else", "kind": "turn", "lane": "other"} for t in TOPICS]
    )
    assert recall.index_add(path, entries, max_vectors=None)
    return path


def test_search_never_crosses_a_wall(tmp_path, fake_embedder):
    path = _three_lanes(tmp_path)
    hits = lanes.search(path, "what about the raven then", "tavern", top_k=8)
    assert hits and {h["lane"] for h in hits} == {"tavern"}
    # "other" holds a raven turn too, and stays walled even when it would score as well
    assert all(h["lane"] != "other" for h in lanes.search(path, "the raven and the tide", "tavern", ["harbour"], top_k=8))


def test_search_puts_own_lane_hits_first(tmp_path, fake_embedder):
    path = _three_lanes(tmp_path)
    hits = lanes.search(path, "the lantern and the tide", "harbour", ["tavern"], top_k=6)
    seen = [h["lane"] for h in hits]
    assert seen and seen == sorted(seen, key=lambda l: l != "harbour") and "tavern" in seen
    own = [h["score"] for h in hits if h["lane"] == "harbour"]
    assert own == sorted(own, reverse=True)


def test_search_without_the_embedder_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "available", lambda: False)
    assert lanes.search(tmp_path / "none.vec.npz", "what about the raven then", "a") == []


# --- the bridged block ---------------------------------------------------------------------

DEPLOY = LaneView("Deploy keys", "- Rotated keys on web-1.\n- web-2 refused the key.\n"
                  "- Fixed the .ssh owner on web-2.\nWhere things stand: web-3 is left.")
TRIP = LaneView("Lisbon trip", "- Chose Baixa for the hotel.\n- Booked Sintra for Tuesday.",
                state="hotel not booked yet")


def test_bridge_block_puts_every_state_in_before_any_notes():
    block = lanes.bridge_block([DEPLOY, TRIP], 160)
    assert block.startswith(lanes.BRIDGE_HEADER)
    assert "[Deploy keys] Where things stand: web-3 is left." in block
    assert "[Lisbon trip] Where things stand: hotel not booked yet" in block
    assert len(block) <= 160


def test_bridge_block_keeps_the_newest_notes_in_order():
    block = lanes.bridge_block([DEPLOY], 1000)
    lines = block.splitlines()
    assert lines[2:] == ["- Rotated keys on web-1.", "- web-2 refused the key.", "- Fixed the .ssh owner on web-2."]
    small = lanes.bridge_block([DEPLOY], len(lines[0]) + len(lines[1]) + 40)
    assert small.splitlines()[2:] == ["- Fixed the .ssh owner on web-2."]


def test_bridge_block_drops_lanes_that_do_not_fit_and_can_be_empty():
    assert lanes.bridge_block([], 500) == "" and lanes.bridge_block([DEPLOY], 10) == ""
    block = lanes.bridge_block([LaneView("x" * 300), TRIP], 120)
    assert "[Lisbon trip]" in block and "xxx" not in block


# --- suggesting bridges --------------------------------------------------------------------

def _suggest_index(tmp_path):
    path = tmp_path / "s.vec.npz"
    lanes_ = {
        "tavern": ["Mira saw the raven over the harbour", "Eli owes a debt to the harbour master",
                   "The lantern by the harbour went out"],
        "harbour": ["The raven landed on the harbour wall", "The debt is paid at the harbour office",
                    "A lantern hangs over the harbour steps"],
        "bakery": ["The oven needs an hour to heat", "Rye flour feeds the starter",
                   "The flour sack by the oven is empty"],
        "taxes": ["The tax form is due Friday", "The visa fee is not a tax deduction",
                  "Keep the tax receipts for the visa"],
        "bread": ["Heat the oven for an hour first", "Weigh the flour for the bread",
                  "The oven and the flour are ready"],
        # its queries land in the bakery or bread lanes, but theirs land in each other, not here
        "kitchen": ["An oven and a ferry", "Flour and a ferry", "Oven, flour and the sister"],
    }
    entries = [{"text": t, "kind": "turn", "lane": l} for l, ts in lanes_.items() for t in ts]
    assert recall.index_add(path, entries, max_vectors=None)
    return path


def test_related_suggests_mutual_lanes_with_evidence(tmp_path, fake_embedder):
    path = _suggest_index(tmp_path)
    got = lanes.related(path, "tavern", names=[("mira", "Mira"), ("eli", "Eli")])
    assert [r.lane for r in got] == ["harbour"]
    r = got[0]
    assert r.share >= lanes.RELATED_MIN_SHARE and r.back >= lanes.RELATED_MIN_SHARE
    assert r.evidence and all(len(e) == 3 for e in r.evidence)
    assert r.shared_names == []                                   # the harbour lane names nobody


def test_related_needs_the_votes_both_ways(tmp_path, fake_embedder):
    path = _suggest_index(tmp_path)
    assert [r.lane for r in lanes.related(path, "bakery")] == ["bread"]
    assert lanes.related(path, "kitchen") == []         # one-sided: nothing votes back


def test_related_skips_excluded_lanes(tmp_path, fake_embedder):
    path = _suggest_index(tmp_path)
    assert lanes.related(path, "tavern", exclude=["harbour"]) == []


def test_related_without_an_index_or_embedder_is_empty(tmp_path, monkeypatch):
    assert lanes.related(tmp_path / "none.vec.npz", "a") == []
    monkeypatch.setattr(embeddings, "available", lambda: False)
    assert lanes.related(tmp_path / "none.vec.npz", "a") == []


# --- promotion candidates ------------------------------------------------------------------

def _choose(label, conf):
    async def choose(text, question, labels):
        return (label, conf)
    return choose


def test_about_user_needs_a_confident_backend():
    ask = lambda c: asyncio.run(facts.about_user(c, "The user prefers short answers."))  # noqa: E731
    assert ask(_choose("user", 0.9)) is True
    assert ask(_choose("task", 0.9)) is False
    assert ask(_choose("user", 0.5)) is None
    assert ask(None) is None


def test_across_lanes_counts_each_lane_once(monkeypatch):
    monkeypatch.setattr(embeddings, "available", lambda: False)      # string matching
    got = facts.across_lanes({
        "deploy": ["The user prefers short answers.", "web-2 runs nginx.", "The user prefers short answers."],
        "trip": ["the user prefers short answers", "The hotel is in Baixa."],
        "taxes": ["The user prefers short answers."],
    })
    assert got[0].text == "The user prefers short answers."
    assert got[0].lanes == ["deploy", "trip", "taxes"]
    assert len(got[0].variants) == 3
    assert {tuple(g.lanes) for g in got[1:]} == {("deploy",), ("trip",)}


def test_across_lanes_catches_rewordings_with_the_embedder(fake_embedder):
    got = facts.across_lanes({"a": ["Pays tax by the visa deadline"], "b": ["The visa and the tax are due"],
                              "c": ["Likes the harbour"]})
    assert got[0].lanes == ["a", "b"] and got[-1].lanes == ["c"]


def test_across_lanes_of_nothing():
    assert facts.across_lanes({}) == [] and facts.across_lanes({"a": ["", "  "]}) == []


# --- review fixes --------------------------------------------------------------------------

def test_a_witness_list_is_matched_by_name_not_by_substring():
    ok = lanes.where("scene", witness="Ann")
    assert not ok({"lane": "scene", "witnesses": "Annabel"})       # a string is not a list
    assert not ok({"lane": "scene", "witnesses": ["Annabel"]})
    assert ok({"lane": "scene", "witnesses": ("Ann",)})


def test_an_excluded_lane_keeps_its_votes(tmp_path, fake_embedder):
    path = tmp_path / "x.vec.npz"
    entries = (
        [{"text": t, "kind": "turn", "lane": "tavern"} for t in
         ["The raven over the harbour", "A debt at the harbour", "The lantern at the harbour"]]
        + [{"text": t, "kind": "turn", "lane": "harbour"} for t in
           ["The raven over the harbour wall", "The debt paid at the harbour", "A lantern on the harbour"]]
        + [{"text": t, "kind": "turn", "lane": "docks"} for t in
           ["The raven by the ferry", "A debt to the ferry", "The lantern by the ferry"]]
        + [{"text": t, "kind": "turn", "lane": "bakery"} for t in
           ["The oven is hot today", "The flour is in the oven", "Rye flour for the oven"]]
    )
    assert recall.index_add(path, entries, max_vectors=None)
    assert [r.lane for r in lanes.related(path, "tavern")] == ["harbour"]
    # harbour already bridged: tavern's votes stay with it, not passed on to the docks
    assert lanes.related(path, "tavern", exclude=["harbour"]) == []


def test_short_turns_do_not_dilute_the_share(tmp_path, fake_embedder):
    path = tmp_path / "s.vec.npz"
    short = ["Absolutely, wonderful!", "Understood, thanks!!!!!", "Certainly, darling!!!!",
             "Perfect, splendid!!!!!!", "Agreed, naturally!!!!!"]          # indexed, too short to ask
    entries = (
        [{"text": t, "kind": "turn", "lane": "tavern"} for t in
         ["The raven over the harbour", "A debt at the harbour", "The lantern at the harbour", *short]]
        + [{"text": t, "kind": "turn", "lane": "harbour"} for t in
           ["The raven over the harbour wall", "The debt paid at the harbour", "A lantern on the harbour"]]
        + [{"text": t, "kind": "turn", "lane": "bakery"} for t in
           ["The oven is hot today", "The flour is in the oven", "Rye flour for the oven"]]
    )
    assert recall.index_add(path, entries, max_vectors=None)
    got = lanes.related(path, "tavern")
    assert [r.lane for r in got] == ["harbour"] and got[0].share == 1.0


def test_entries_without_a_real_lane_never_collect_votes(tmp_path, fake_embedder):
    path = _suggest_index(tmp_path)
    recall.index_add(path, [{"text": t, "kind": "turn", "lane": None} for t in
                            ["Mira saw the raven over the harbour", "The debt at the harbour"]],
                     max_vectors=None)
    assert all(r.lane is not None for r in lanes.related(path, "tavern"))
    assert [r.lane for r in lanes.related(path, "tavern")] == ["harbour"]


def test_search_fills_own_lane_hits_first(tmp_path, fake_embedder):
    path = tmp_path / "o.vec.npz"
    entries = (
        [{"text": t, "kind": "turn", "lane": "tavern"} for t in
         ["The tide and the raven", "The raven and the tide again", "Raven, tide, raven"]]
        + [{"text": t, "kind": "turn", "lane": "harbour"} for t in
           ["The tide turned at dawn", "The oven at the inn", "Flour for the inn", "The tax office"]]
    )
    assert recall.index_add(path, entries, max_vectors=None)
    hits = lanes.search(path, "the tide and the raven", "harbour", ["tavern"], top_k=2)
    assert [h["lane"] for h in hits] == ["harbour", "tavern"]


def test_a_long_state_is_trimmed_not_the_lane_dropped():
    block = lanes.bridge_block([LaneView("Deploy keys", state="x" * 300), TRIP], 120)
    assert "[Deploy keys] Where things stand: xxx" in block and "…" in block
    assert len(block) <= 120


def test_notes_get_one_bullet():
    block = lanes.bridge_block([LaneView("Ferry", "* Mira owes the ferryman\n• The tide is late")], 500)
    assert block.splitlines()[2:] == ["- Mira owes the ferryman", "- The tide is late"]


def test_across_lanes_joins_a_lanes_own_rewordings(fake_embedder):
    got = facts.across_lanes({
        "a": ["Pays the tax for the visa", "The tax and visa at the harbour"],   # one fact, twice
        "b": ["Visa tax paid at the harbour"],
        "c": ["The visa tax"],
    }, threshold=0.8)
    assert len(got) == 1 and got[0].lanes == ["a", "b", "c"]
