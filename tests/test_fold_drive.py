"""fold.drive: passes run in order, and only whole turns are committed (issue #11)."""
import asyncio
from types import SimpleNamespace as M

from muninn import fold


def _render(ms):
    return "\n".join(m.content for m in ms if m.role != "system")


def _turns(*texts):
    return [M(role="system" if t is None else "user", content=t or "") for t in texts]


LONG = " ".join(f"w{i}" for i in range(60))          # ~250 chars: split at budget 100


def _run(messages, step, state, start=0, upto=None, budget=100):
    upto = len(messages) if upto is None else upto
    return asyncio.run(fold.drive(messages, start, upto, _render, step, state, budget=budget))


def _collect(state, p):
    state.append((p.start, p.end, p.piece, p.pieces, p.transcript, [m.content for m in p.messages]))
    return state


def test_ordinary_chunks_commit_one_by_one():
    msgs = _turns("a" * 60, "b" * 60, "c" * 60)
    run = _run(msgs, _collect, [])
    assert [(s, e) for s, e, *_ in run.state] == [(0, 1), (1, 2), (2, 3)]
    assert run.end == 3 and run.units == 3 and run.passes == 3 and run.stopped == ""


def test_a_split_turn_is_one_unit_and_its_turn_is_given_once():
    msgs = _turns("short", LONG, "after")
    run = _run(msgs, _collect, [])
    split = [x for x in run.state if x[0] == 1]
    assert len(split) >= 3 and all(x[1] == 2 for x in split)               # one unit: [1, 2)
    assert [x[2] for x in split] == list(range(1, len(split) + 1))
    assert [x[5] for x in split] == [[]] * (len(split) - 1) + [[LONG]]     # turn on the last piece
    assert " ".join(x[4] for x in split).split() == LONG.split()           # nothing lost
    assert run.end == 3 and run.units == 3


def test_text_is_the_whole_turn_on_every_piece():
    msgs = _turns(LONG)
    seen = []
    _run(msgs, lambda s, p: seen.append(p.text) or s, None)
    assert seen and all(t == LONG for t in seen)


def test_a_refused_piece_rolls_back_the_whole_turn():
    msgs = _turns("short", LONG, "after")
    def step(state, p):
        if p.start == 1 and p.piece == 2:
            return None                                          # refused mid-turn
        state["notes"].append(p.transcript)
        return state
    initial = {"notes": []}
    run = _run(msgs, step, initial)
    assert run.state["notes"] == ["short"]                      # nothing of the long turn
    assert run.end == 1 and run.stopped == "refused" and run.pieces_dropped == 2
    assert initial == {"notes": []}                             # the caller's object untouched


def test_a_first_turn_split_and_refused_commits_nothing():
    msgs = _turns(LONG, "after")
    calls = []
    def step(state, p):
        calls.append(p.piece)
        return None if p.piece == 2 else state + [p.transcript]
    run = _run(msgs, step, [])
    assert run.state == [] and run.end == 0 and run.units == 0 and calls == [1, 2]


def test_an_exception_stops_like_a_refusal_and_keeps_what_landed():
    msgs = _turns("a" * 60, "b" * 60, "c" * 60)
    def step(state, p):
        if p.start == 2:
            raise RuntimeError("backend down")
        return state + [p.start]
    run = _run(msgs, step, [])
    assert run.state == [0, 1] and run.end == 2 and run.stopped == "failed: backend down"


def test_async_steps_work():
    async def step(state, p):
        await asyncio.sleep(0)
        return state + 1
    assert _run(_turns("a" * 60, "b" * 60), step, 0).state == 2


def test_nothing_to_fold_still_moves_the_mark():
    msgs = _turns(None, None, None)
    run = _run(msgs, _collect, [])
    assert run.state == [] and run.end == 3 and run.passes == 0


def test_a_trailing_system_only_stretch_is_covered_by_the_end_mark():
    msgs = _turns("a" * 99, None, None)               # fills the budget: the tail is its own,
    assert fold.fold_chunks(msgs, 0, 3, _render, 100) == [(1, "a" * 99)]   # skipped, chunk
    run = _run(msgs, _collect, [])
    assert [(s, e) for s, e, *_ in run.state] == [(0, 1)] and run.end == 3


def test_start_and_upto_bound_the_range():
    msgs = _turns("a" * 60, "b" * 60, "c" * 60, "d" * 60)
    run = _run(msgs, _collect, [], start=1, upto=3)
    assert [(s, e) for s, e, *_ in run.state] == [(1, 2), (2, 3)] and run.end == 3


def test_an_empty_range_does_nothing():
    run = _run(_turns("a"), _collect, [], start=1, upto=1)
    assert run.state == [] and run.end == 1 and run.passes == 0


def _refuse_second_piece_of_long(state, p):
    if p.pieces > 1 and p.piece == 2:
        return None
    return state + [(p.start, p.end, p.pieces, p.transcript)]


def test_a_split_turn_after_a_system_turn_is_still_one_unit():
    # The first piece's end (the long turn's own index) is past the previous unit's end when
    # a system-only stretch was skipped: it must not be committed as a unit of its own.
    for msgs, long_at in ((_turns(None, LONG), 1), (_turns("a" * 99, None, LONG), 2)):
        run = _run(msgs, _refuse_second_piece_of_long, [])
        assert all(LONG.split()[0] not in t for *_, t in run.state)       # nothing of LONG
        assert run.end <= long_at and run.stopped == "refused"


def test_the_unit_after_a_skipped_stretch_covers_it():
    msgs = _turns("a" * 99, None, LONG)
    seen = []
    def step(state, p):
        seen.append((p.start, p.end, p.pieces, [m.content for m in p.messages]))
        return state
    run = _run(msgs, step, [])
    split = [x for x in seen if x[2] > 1]
    assert {(s, e) for s, e, *_ in split} == {(1, 3)}                    # one unit, system turn in it
    assert split[-1][3] == ["", LONG] and all(x[3] == [] for x in split[:-1])
    assert run.end == 3


def test_clone_or_render_failing_stops_without_raising():
    class Uncopyable:
        def __deepcopy__(self, memo):
            raise TypeError("cannot copy")
    run = _run(_turns("a" * 60), lambda s, p: s, Uncopyable())
    assert run.stopped == "failed: cannot copy" and run.end == 0

    def bad_render(ms):
        raise ValueError("odd message")
    run = asyncio.run(fold.drive(_turns("a"), 0, 1, bad_render, lambda s, p: s, []))
    assert run.stopped == "failed: odd message" and run.end == 0


def test_upto_past_the_end_is_clamped():
    run = _run(_turns("a" * 60, "b" * 60), _collect, [], upto=9)
    assert run.end == 2


def test_drive_labels_later_pieces_and_keeps_text_as_rendered():
    msgs = [M(role="user", content=LONG)]
    seen = []
    render = lambda ms: "\n".join(f"Brian: {m.content}" for m in ms)
    run = asyncio.run(fold.drive(msgs, 0, 1, render, lambda s, p: seen.append(p) or s, [], budget=100,
                                 label=lambda m: "Brian"))
    assert run.end == 1 and len(seen) > 2
    assert seen[0].transcript.startswith("Brian: ")
    assert all(p.transcript.startswith("Brian (continued): ") for p in seen[1:])
    assert all(p.text == "Brian: " + LONG for p in seen)
