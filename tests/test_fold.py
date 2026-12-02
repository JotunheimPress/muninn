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
