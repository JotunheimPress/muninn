"""An optional choice backend for the decisions memory makes (issue #17).

Some memory steps are a choice between a few labels, not writing: is a turn worth
reading for facts, does a fact last or end, how intimate is a passage. A generating model
handles those badly. It invents an answer where "nothing" is right, and its reply has to
be parsed. A choice backend answers a multiple-choice question from the model's label
probabilities: a label and a confidence, with nothing to parse.

The app passes one in, as it passes `generate`:

    async def choose(text, question, labels) -> (label, confidence) | None

`text` is what the question is about, `question` the question, and `labels` maps each
label to a description of when it applies. The answer is one of the labels with the
backend's confidence in it (0..1), or None when the backend is off, down or unsure.

**No step depends on a backend being there.** Every step that takes `choose` falls back to
what it did without one, so `choose=None`, `None` answers and errors all give the old
behaviour.
"""
from __future__ import annotations

from typing import Awaitable, Callable, Mapping, Optional

Choose = Callable[[str, str, Mapping[str, str]], Awaitable[Optional[tuple[str, float]]]]

TEXT_MAX_CHARS = 4000        # what one question reads of `text`; a backend may take less


async def ask(choose: Optional[Choose], text: str, question: str,
              labels: Mapping[str, str]) -> Optional[tuple[str, float]]:
    """`choose`'s answer, or None when there is no backend, or no usable answer.

    Never raises: an exception from the backend, a label not in `labels` or a confidence
    that isn't a number all read as "no answer", so the caller falls back."""
    if choose is None or not (text or "").strip():
        return None
    try:
        got = await choose(text[:TEXT_MAX_CHARS], question, labels)
        if got is None:
            return None
        label, conf = got
        conf = float(conf)
    except Exception:                             # noqa: BLE001 — best effort
        return None
    if label not in labels or not 0.0 <= conf <= 1.0:
        return None
    return label, conf
