"""fold_chunks: a turn longer than the whole budget is folded in several passes, not cut."""
from types import SimpleNamespace

from muninn import fold


def _render(ms):
    return "\n".join(m.content for m in ms)


def test_a_turn_longer_than_the_budget_loses_nothing():
    words = [f"w{i}" for i in range(400)]
    msgs = [SimpleNamespace(content="short"), SimpleNamespace(content=" ".join(words)),
            SimpleNamespace(content="after")]
    chunks = fold.fold_chunks(msgs, 0, 3, _render, budget=200)
    assert all(len(t) <= 200 for _, t in chunks)
    long = [t for end, t in chunks if t not in ("short", "after")]
    assert " ".join(long).split() == words                    # every word, in order, none split
    ends = [end for end, _ in chunks]
    assert ends == sorted(ends) and ends[-1] == 3
    assert [end for end, t in chunks if t in long] == [1] * (len(long) - 1) + [2]


def test_a_word_longer_than_the_budget_is_cut_mid_word():
    msgs = [SimpleNamespace(content="x" * 25)]
    assert fold.fold_chunks(msgs, 0, 1, _render, budget=10) == [(0, "x" * 10), (0, "x" * 10), (1, "x" * 5)]


def _labelled(ms):
    return "\n".join(f"{m.who}: {m.content}" for m in ms)


LONG = " ".join(f"w{i}" for i in range(400))
WHO = lambda m: m.who                                             # noqa: E731


def test_later_pieces_of_a_split_turn_name_their_speaker():
    msgs = [SimpleNamespace(who="Brian", content=LONG)]
    chunks = fold.fold_chunks(msgs, 0, 1, _labelled, budget=200, label=WHO)
    texts = [t for _, t in chunks]
    assert len(texts) > 2 and texts[0].startswith("Brian: w0 ")
    assert all(t.startswith("Brian (continued): ") for t in texts[1:])
    assert all(len(t) <= 200 for t in texts)                     # prefix included
    words = " ".join(t.replace("Brian (continued): ", "") for t in texts).split()
    assert words == ["Brian:"] + LONG.split()                     # nothing lost or doubled


def test_without_label_pieces_are_bare_even_when_the_text_looks_labelled():
    # Guessing would invent a speaker "Note" here; only the app knows who spoke.
    msgs = [SimpleNamespace(content="Note: " + LONG)]
    bare = fold.fold_chunks(msgs, 0, 1, _render, budget=200)
    assert not any("(continued)" in t for _, t in bare)
    assert " ".join(t for _, t in bare).split() == ["Note:"] + LONG.split()
    blank = fold.fold_chunks([SimpleNamespace(who="Brian", content=LONG)], 0, 1, _labelled,
                             budget=200, label=lambda m: "")
    assert not any("(continued)" in t for _, t in blank)


def test_a_custom_continued_prefix():
    msgs = [SimpleNamespace(who="Mira", content=LONG)]
    chunks = fold.fold_chunks(msgs, 0, 1, _labelled, budget=200, label=WHO,
                              continued=lambda l: f"[{l}, cont.] ")
    assert all(t.startswith("[Mira, cont.] ") and len(t) <= 200 for _, t in chunks[1:])


def test_a_prefix_too_big_for_the_budget_is_left_off():
    msgs = [SimpleNamespace(who="Bartholomew", content=LONG)]
    tiny = fold.fold_chunks(msgs, 0, 1, _labelled, budget=48, label=WHO)   # prefix 25 > 48 // 2
    assert not any("(continued)" in t for _, t in tiny) and all(len(t) <= 48 for _, t in tiny)
    edge = fold.fold_chunks(msgs, 0, 1, _labelled, budget=50, label=WHO)   # 25 == 50 // 2: kept
    assert all(t.startswith("Bartholomew (continued): ") and len(t) <= 50 for _, t in edge[1:])


def test_a_turn_that_fits_is_never_prefixed():
    msgs = [SimpleNamespace(who="Brian", content="short"), SimpleNamespace(who="Mira", content="ok")]
    assert fold.fold_chunks(msgs, 0, 2, _labelled, budget=200, label=WHO) == [(2, "Brian: short\nMira: ok")]


def _spaced(ms):
    return "\n\n".join(f"{m.who}: {m.content}" for m in ms)


def test_a_render_with_wider_joins_never_splits_several_turns():
    # Turns joined by blank lines render longer than their per-turn sizes add up to. The span
    # gives a turn back instead of being cut, so no piece mixes speakers under one label.
    msgs = [SimpleNamespace(who=w, content=" ".join(["x"] * 21)) for w in ("Brian", "Mira", "Zedd", "Quin")]
    budget = sum(len(_spaced([m])) + 1 for m in msgs)            # what the per-turn sizes add to
    assert len(_spaced(msgs)) > budget                            # the real render is longer
    chunks = fold.fold_chunks(msgs, 0, 4, _spaced, budget=budget, label=WHO)
    assert [e for e, _ in chunks] == [3, 4]                       # (labels on: still no mix-up)
    assert all(len(t) <= budget and "(continued)" not in t for _, t in chunks)
    assert chunks[1][1].startswith("Quin: ")
