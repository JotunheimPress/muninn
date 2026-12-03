"""The same chat with Muninn underneath: the "after" of the wiki page "Adding Memory to a
Basic Chat". tests/test_examples.py runs it, so it stays in step with the API.

`llm` needs `await chat(messages, max_tokens)`, `await generate(prompt, params)`,
`await generate_full(prompt, params) -> (text, truncated)` and `max_context()`.
"""
import asyncio
import json
import logging
import os
import re
from pathlib import Path

from muninn import checks, consolidate, context, fold, recall, rolling

log = logging.getLogger("chat")

SYSTEM = "You are a helpful assistant."
FACTS_PROMPT = ("List facts about the user that will still be true next week: preferences, "
                "their setup, standing instructions. One per line, starting \"- \". "
                "If there are none, answer \"None\".")
KEEP_TURNS = 12          # the newest turns stay verbatim, if the window holds them
FACTS_CAP = 60           # long-term store: the oldest facts go past this
FACTS_CHARS = 2400       # long-term block in the prompt
REPLY_TOKENS = 400
RETRY_AFTER = 6          # after a refused fold, wait this many new messages before trying again
USER_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def speaker(m):
    return "User" if m["role"] == "user" else "Assistant"


def render(msgs):
    return "\n".join(f"{speaker(m)}: {m['content']}" for m in msgs)


def newest_that_fit(items, chars):
    out, used = [], 0
    for item in reversed(items):
        used += len(item) + 3
        if used > chars:
            break
        out.append(item)
    return consolidate.render(out[::-1])


class Store:
    """One JSON file per user, plus that user's recall index. Swap for your database."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, user, suffix):
        if not USER_ID.match(user):                  # never let an id pick the path
            raise ValueError(f"bad user id: {user!r}")
        return self.root / f"{user}{suffix}"

    def load(self, user):
        p = self._path(user, ".json")
        if p.exists():
            return json.loads(p.read_text())
        return {"history": [], "summary": "", "folded": 0, "facts": [], "retry_at": 0}

    def save(self, user, mem):
        p = self._path(user, ".json")
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(mem))
        os.replace(tmp, p)                           # a crash mid-write can't tear the file

    def index(self, user):
        return self._path(user, ".vec.db")


class MemoryChat:
    def __init__(self, llm, store, user):
        self.llm, self.store, self.user = llm, store, user
        self.mem = store.load(user)              # survives the session
        self.index = store.index(user)
        self.window = context.effective(0, llm.max_context())
        # If several MemoryChat objects can serve one user, they must share this lock.
        self.lock = asyncio.Lock()

    # -- read path: every turn, before the request -----------------------------------
    def system_block(self, user_text):
        facts = newest_that_fit(self.mem["facts"], FACTS_CHARS)
        hits = recall.index_search(self.index, user_text)          # [] when unsure
        found = ""
        if recall.recall_block(hits, recall.RECALL_RESERVE_CHARS, already_shown=facts):
            # recall borrows from the facts block, never adds; then it skips only what
            # the smaller facts block still shows
            facts = newest_that_fit(self.mem["facts"], FACTS_CHARS - recall.RECALL_RESERVE_CHARS)
            found = recall.recall_block(hits, recall.RECALL_RESERVE_CHARS, already_shown=facts)
        parts = [SYSTEM,
                 facts and f"What you know about the user:\n{facts}",
                 self.mem["summary"] and f"Earlier conversations:\n{self.mem['summary']}",
                 found]
        return {"role": "system", "content": "\n\n".join(p for p in parts if p)}

    def build_prompt(self, user_text):
        fixed = [self.system_block(user_text)]
        unfolded = self.mem["history"][self.mem["folded"]:]
        unfolded = unfolded + [{"role": "user", "content": user_text}]
        kept, dropped = context.fit_history(fixed, unfolded, self.window,
                                            context.reply_reserve(REPLY_TOKENS))
        if dropped:      # after_reply folds what the window can't hold, so this is rare
            log.info("%d unfolded messages left out of the prompt", dropped)
        return fixed + kept

    async def send(self, user_text):
        # One turn at a time per user, write path included: a turn's prompt must never be
        # built while the last turn's memory is half written. To answer sooner, stream the
        # reply out from inside the lock, then run after_reply; the next turn waits either way.
        async with self.lock:
            reply = await self.llm.chat(self.build_prompt(user_text), max_tokens=REPLY_TOKENS)
            await self.after_reply(user_text, reply)
        return reply

    # -- write path: after the reply, under the lock ------------------------------------
    async def after_reply(self, user_text, reply):
        history = self.mem["history"]
        history += [{"role": "user", "content": user_text},
                    {"role": "assistant", "content": reply}]
        # Fold everything but the newest KEEP_TURNS, and anything older that the window
        # can't hold, so no turn is in neither the summary nor the prompt.
        _, dropped = context.fit_history([self.system_block("")], history[self.mem["folded"]:],
                                         self.window, context.reply_reserve(REPLY_TOKENS))
        upto = max(len(history) - KEEP_TURNS, self.mem["folded"] + dropped)
        if upto > self.mem["folded"] and len(history) >= self.mem.get("retry_at", 0):
            await self.fold(upto)
        self.store.save(self.user, self.mem)

    async def fold(self, upto):
        async def step(state, p):
            r = await rolling.fold(self.llm.generate_full, state["summary"], p.transcript,
                                   what="these conversations", who="the user",
                                   speakers=["User", "Assistant"], repair=self.llm.generate)
            if r.summary is None:
                return None                                # refused: nothing of this turn lands
            # per piece rather than once per turn: a split turn's whole text (p.text)
            # wouldn't fit the window, and a piece always does
            facts = await self.extract(p.transcript, state["facts"])
            return {"summary": r.summary, "facts": facts}

        old = self.mem["folded"]
        start = {"summary": self.mem["summary"], "facts": self.mem["facts"]}
        run = await fold.drive(self.mem["history"], old, upto, render, step,
                               start, budget=fold.fold_budget(self.window), label=speaker)
        if run.stopped:
            log.warning("fold stopped at turn %d: %s", run.end, run.stopped)
            self.mem["retry_at"] = len(self.mem["history"]) + RETRY_AFTER   # don't retry every turn
        self.mem.update(summary=run.state["summary"], facts=run.state["facts"], folded=run.end)
        # Index turns once they leave the verbatim history, so recall never repeats a turn
        # that is still in the prompt word for word.
        turns = [{"text": m["content"], "kind": "turn"}
                 for m in self.mem["history"][old:run.end] if m["role"] == "user"]
        if turns:
            recall.index_add(self.index, turns)
        recall.index_add(self.index, [{"text": f, "kind": "fact"} for f in self.mem["facts"]],
                         replace_kind="fact")

    async def extract(self, transcript, known):
        answer = await self.llm.generate(
            f"{FACTS_PROMPT}\n\nAlready known:\n{consolidate.render(known)}\n\n"
            f"Conversation:\n{transcript}", {"max_length": 200})
        if consolidate.says_none(answer):
            return known
        new = checks.keep_facts(consolidate.bullets(answer), prompt=FACTS_PROMPT)
        kept, _added, _evicted = consolidate.append(known, new, FACTS_CAP)
        return kept
