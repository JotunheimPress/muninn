"""Splitting a range of turns into context-sized fold passes.

Every memory fold (a session summary, a cross-session memory, an assistant's
notes) renders a stretch of turns as a transcript and asks the model to fold it
into what it already has. This module decides how much transcript one pass may
carry and where the passes break. What the pass *says* — the prompt — belongs to
the caller's profile.
"""
from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Sequence, Union

from muninn import context

# How much transcript one fold pass may carry. Sized from the effective context
# window (muninn.context: the backend's real limit, or a smaller one the app's
# settings chose), passed in as `context_tokens`; FOLD_CONTEXT_TOKENS is only the
# default when no caller says. A range larger than this is folded in successive
# passes rather than truncated — see fold_chunks() for why truncation is not an
# option here.
#
# Budgeted at 4.0 chars/token even though ~5.0 was measured: that
# figure is an average over one corpus, not a floor, and the whole point of this
# cap is the case where it is wrong. The reserve covers the instructions, the
# existing memory (LONGTERM_BUDGET_CHARS) or the Known-facts list quoted back to
# extract_auto_facts (up to 40 x 200 chars — the binding case), and the reply
# being generated (summary_max_tokens, up to 1200). At 4.0 the worst prompt of
# either kind lands ~6% under the window; at the measured 5.0 it is ~25% under.
# The cost of being wrong the other way is one extra pass, so err low.
FOLD_CONTEXT_TOKENS = context.DEFAULT_CONTEXT
FOLD_CHARS_PER_TOKEN = 4.0
FOLD_RESERVE_TOKENS = 3000
FOLD_TRANSCRIPT_CHARS = int((FOLD_CONTEXT_TOKENS - FOLD_RESERVE_TOKENS) * FOLD_CHARS_PER_TOKEN)


def fold_budget(context_tokens: int) -> int:
    """Transcript characters one fold pass may carry in a `context_tokens` window."""
    return context.fold_transcript_chars(context_tokens, FOLD_RESERVE_TOKENS)


def fold_chunks(messages: Sequence, start: int, upto: int,
                render: Callable[[Sequence], str],
                budget: int = FOLD_TRANSCRIPT_CHARS) -> list[tuple[int, str]]:
    """Split [start, upto) into (end_index, transcript) passes that each fit `budget`.

    `render(messages)` turns a slice of turns into transcript text (speaker labels,
    macro substitution — the app's business); it must return "" for a slice with
    nothing worth folding, such as system-only turns.

    A long backlog — the first idle sweep of a finished chat, or a session that
    ran well past the threshold — renders a transcript that can exceed the whole
    context window. KoboldCPP truncates from the FRONT with no error, so the
    casualty is the fold prompt itself: the fold runs with none of the rules
    above it, which is precisely the tuning that was hardest to get right.

    Truncating the transcript instead would be worse than useless — it drops
    events without saying so, and the fold is the ONLY thing standing between
    those turns and being forgotten. Successive passes keep every rule in every
    pass and lose nothing; it is what repeated threshold folds already do.
    That holds inside one turn too: a turn longer than the whole budget becomes
    several passes, and every pass but its last ends at the turn's own index
    (so end indices may repeat, but never go backwards).
    """
    chunks: list[tuple[int, str]] = []
    lo = start
    while lo < upto:
        hi, size = lo, 0
        while hi < upto:
            line = len(render(messages[hi:hi + 1])) + 1
            if size and size + line > budget:
                break
            size += line
            hi += 1
        hi = max(hi, lo + 1)          # one turn longer than the whole budget: take it alone
        text = render(messages[lo:hi])
        if text.strip():              # skip system-only stretches
            pieces = _split(text, budget)
            # A turn too long for one pass is folded in several, never cut short. Only the
            # last piece ends at `hi`: the others end at `lo`, so a caller that records its
            # progress after each pass never marks the turn folded before all of it is.
            chunks += [(lo, p) for p in pieces[:-1]] + [(hi, pieces[-1])]
        lo = hi
    return chunks


def _split(text: str, budget: int) -> list[str]:
    """`text` in pieces of at most `budget` characters, broken at whitespace where one
    falls in the second half of a piece, otherwise mid-word."""
    budget = max(budget, 1)
    pieces = []
    while len(text) > budget:
        cut = text.rfind(" ", budget // 2, budget + 1)
        cut = text.rfind("\n", budget // 2, budget + 1) if cut < 0 else cut
        cut = budget if cut <= 0 else cut
        pieces.append(text[:cut])
        text = text[cut:].lstrip()
    return pieces + [text] if text or not pieces else pieces


# ---------------------------------------------------------------------------
# The fold driver: run the passes, commit only whole turns (issue #11)
# ---------------------------------------------------------------------------

@dataclass
class Pass:
    """One call of a fold step: a piece of a unit. A unit is one ordinary chunk, or all
    the pieces of one turn too long for a single pass."""
    transcript: str               # this piece's transcript: what goes in the prompt
    start: int                    # the unit's span of turns, [start, end)
    end: int
    piece: int = 1                # 1-based, within the unit
    pieces: int = 1
    messages: Sequence = ()       # the turns the unit completes: on the final piece only
    text: str = ""                # the unit's whole transcript (all its pieces)

    @property
    def final(self) -> bool:
        """The unit's last piece: its turns are complete once this one lands."""
        return self.piece == self.pieces


@dataclass
class Run:
    """What `drive` committed."""
    state: Any                    # the state after the last committed unit (the initial one if none)
    end: int                      # turns before this are folded (`start` if nothing was)
    passes: int = 0               # step calls that returned a state, committed or not
    units: int = 0                # units committed
    stopped: str = ""             # why it stopped before `upto`: "refused", "failed: …"; "" = done
    pieces_dropped: int = 0       # pieces of an uncommitted unit thrown away when it stopped


Step = Callable[[Any, Pass], Union[Any, Awaitable[Any]]]


def _units(chunks: list[tuple[int, str]], start: int) -> list[tuple[int, int, list[str]]]:
    """Group `fold_chunks` output into units: (start, end, transcripts). A piece whose end
    doesn't move past the previous unit's is part of the next unit (a split turn)."""
    units, pending, prev = [], [], start
    for end, text in chunks:
        pending.append(text)
        if end > prev:
            units.append((prev, end, pending))
            pending, prev = [], end
    return units


async def drive(messages: Sequence, start: int, upto: int, render: Callable[[Sequence], str],
                step: Step, state: Any, *, budget: int = FOLD_TRANSCRIPT_CHARS,
                clone: Callable[[Any], Any] = copy.deepcopy) -> Run:
    """Fold turns [start, upto) pass by pass, committing only whole turns.

    The passes are `fold_chunks`'. `step(state, p)` (sync or async) is called once per
    piece with the working state and the `Pass`; it returns the new state (it may mutate
    and return the one it was given) or None to refuse, which stops the run.

    Each unit (a chunk, or every piece of one turn too long for a pass) runs on a copy of
    the committed state (`clone`) and is committed only after its last piece. A refusal or
    an exception part-way through drops the copy, so `Run.state` and `Run.end` never hold
    part of a turn: no half-folded turn in a summary that still counts it as unfolded.

    `Pass.messages` (the unit's turns) is given on the final piece only, so per-turn work
    such as fact extraction runs once per turn. `Pass.text` is the whole unit's transcript.

    Never raises: an exception from `step` stops the run as a refusal does
    (`Run.stopped = "failed: …"`). When everything is committed, or nothing in the range
    renders (system-only turns), `Run.end == upto`, so the caller doesn't rescan them.
    Work that can't be undone (index writes, saves) belongs after `drive`, from `Run.state`.
    """
    run = Run(state=state, end=start)
    units = _units(fold_chunks(messages, start, upto, render, budget), start)
    for u_start, u_end, texts in units:
        work = clone(run.state)
        # A split unit is one turn: render it whole rather than re-join the pieces.
        whole = texts[0] if len(texts) == 1 else render(messages[u_start:u_end])
        done = 0
        for i, transcript in enumerate(texts, start=1):
            final = i == len(texts)
            p = Pass(transcript=transcript, start=u_start, end=u_end, piece=i, pieces=len(texts),
                     messages=messages[u_start:u_end] if final else (), text=whole)
            try:
                out = step(work, p)
                if inspect.isawaitable(out):
                    out = await out
            except Exception as exc:                      # noqa: BLE001 — best effort
                print(f"[fold] step failed at turns {u_start}-{u_end}: {exc}", flush=True)
                run.stopped, run.pieces_dropped = f"failed: {exc}", done
                return run
            if out is None:
                run.stopped, run.pieces_dropped = "refused", done
                return run
            work, done = out, done + 1
            run.passes += 1
        run.state, run.end = work, u_end
        run.units += 1
    run.end = max(run.end, upto)
    return run
