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


def test_later_pieces_of_a_split_turn_name_their_speaker():
    msgs = [SimpleNamespace(who="Brian", content=LONG)]
    chunks = fold.fold_chunks(msgs, 0, 1, _labelled, budget=200)
    texts = [t for _, t in chunks]
    assert len(texts) > 2 and texts[0].startswith("Brian: w0 ")
    assert all(t.startswith("Brian (continued): ") for t in texts[1:])
    assert all(len(t) <= 200 for t in texts)                     # prefix included
    words = " ".join(t.replace("Brian (continued): ", "") for t in texts).split()
    assert words == ["Brian:"] + LONG.split()                     # nothing lost or doubled


def test_an_unlabelled_render_or_continued_none_leaves_pieces_bare():
    bare = fold.fold_chunks([SimpleNamespace(content=LONG)], 0, 1, _render, budget=200)
    assert not any("(continued)" in t for _, t in bare)
    msgs = [SimpleNamespace(who="Brian", content=LONG)]
    off = fold.fold_chunks(msgs, 0, 1, _labelled, budget=200, continued=None)
    assert not any("(continued)" in t for _, t in off)
    assert " ".join(t for _, t in off).split() == ["Brian:"] + LONG.split()


def test_a_custom_continued_prefix():
    msgs = [SimpleNamespace(who="Mira", content=LONG)]
    chunks = fold.fold_chunks(msgs, 0, 1, _labelled, budget=200, continued=lambda l: f"[{l}, cont.] ")
    assert all(t.startswith("[Mira, cont.] ") and len(t) <= 200 for _, t in chunks[1:])


def test_a_label_too_long_or_a_prefix_too_big_for_the_budget_is_left_off():
    long_label = [SimpleNamespace(who="x" * 60, content=LONG)]
    assert not any("(continued)" in t for _, t in fold.fold_chunks(long_label, 0, 1, _labelled, 200))
    msgs = [SimpleNamespace(who="Bartholomew", content=LONG)]
    tiny = fold.fold_chunks(msgs, 0, 1, _labelled, budget=40)     # prefix 26 > budget // 2
    assert not any("(continued)" in t for _, t in tiny) and all(len(t) <= 40 for _, t in tiny)


def test_a_turn_that_fits_is_never_prefixed():
    msgs = [SimpleNamespace(who="Brian", content="short"), SimpleNamespace(who="Mira", content="ok")]
    assert fold.fold_chunks(msgs, 0, 2, _labelled, budget=200) == [(2, "Brian: short\nMira: ok")]
