"""The same chat with Muninn underneath: the "after" of the wiki page "Adding Memory to a
Basic Chat". tests/test_examples.py runs it, so it stays in step with the API.

`llm` needs `await chat(messages, max_tokens)`, `await generate(prompt, params)`,
`await generate_full(prompt, params) -> (text, truncated)` and `max_context()`.
"""
import json
import logging
from pathlib import Path

from muninn import checks, consolidate, context, fold, recall, rolling

log = logging.getLogger("chat")

SYSTEM = "You are a helpful assistant."
FACTS_PROMPT = ("List facts about the user that will still be true next week: preferences, "
                "their setup, standing instructions. One per line, starting \"- \". "
                "If there are none, answer \"None\".")
KEEP_TURNS = 12          # the newest turns stay verbatim and are never folded yet
FACTS_CAP = 60           # long-term store: the oldest facts go past this
FACTS_CHARS = 2400       # long-term block in the prompt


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

    def load(self, user):
        p = self.root / f"{user}.json"
        if p.exists():
            return json.loads(p.read_text())
        return {"history": [], "summary": "", "folded": 0, "facts": []}

    def save(self, user, mem):
        (self.root / f"{user}.json").write_text(json.dumps(mem))

    def index(self, user):
        return self.root / f"{user}.vec.db"


class MemoryChat:
    def __init__(self, llm, store, user):
        self.llm, self.store, self.user = llm, store, user
        self.mem = store.load(user)              # survives the session
        self.index = store.index(user)
        self.window = context.effective(0, llm.max_context())

    # -- read path: every turn, before the request -----------------------------------
    def build_prompt(self, user_text, max_tokens=400):
        facts = newest_that_fit(self.mem["facts"], FACTS_CHARS)
        hits = recall.index_search(self.index, user_text)          # [] when unsure
        found = recall.recall_block(hits, recall.RECALL_RESERVE_CHARS, already_shown=facts)
        if found:                                                  # recall borrows, never adds
            facts = newest_that_fit(self.mem["facts"], FACTS_CHARS - recall.RECALL_RESERVE_CHARS)
        parts = [SYSTEM,
                 facts and f"What you know about the user:\n{facts}",
                 self.mem["summary"] and f"Earlier conversations:\n{self.mem['summary']}",
                 found]
        fixed = [{"role": "system", "content": "\n\n".join(p for p in parts if p)}]
        unfolded = self.mem["history"][self.mem["folded"]:]
        unfolded = unfolded + [{"role": "user", "content": user_text}]
        kept, _dropped = context.fit_history(fixed, unfolded, self.window,
                                             context.reply_reserve(max_tokens))
        return fixed + kept

    async def send(self, user_text):
        reply = await self.llm.chat(self.build_prompt(user_text), max_tokens=400)
        await self.after_reply(user_text, reply)       # in production: a background task
        return reply

    # -- write path: after the reply ---------------------------------------------------
    async def after_reply(self, user_text, reply):
        self.mem["history"] += [{"role": "user", "content": user_text},
                                {"role": "assistant", "content": reply}]
        recall.index_add(self.index, [{"text": user_text, "kind": "turn"}])
        upto = len(self.mem["history"]) - KEEP_TURNS
        if upto > self.mem["folded"]:
            await self.fold(upto)
        self.store.save(self.user, self.mem)

    async def fold(self, upto):
        async def step(state, p):
            r = await rolling.fold(self.llm.generate_full, state["summary"], p.transcript,
                                   what="these conversations", who="the user",
                                   speakers=["User", "Assistant"], repair=self.llm.generate)
            if r.summary is None:
                return None                                # refused: nothing of this turn lands
            facts = await self.extract(p.transcript, state["facts"])
            return {"summary": r.summary, "facts": facts}

        start = {"summary": self.mem["summary"], "facts": self.mem["facts"]}
        run = await fold.drive(self.mem["history"], self.mem["folded"], upto, render, step,
                               start, budget=fold.fold_budget(self.window), label=speaker)
        if run.stopped:
            log.warning("fold stopped at turn %d: %s", run.end, run.stopped)
        self.mem.update(summary=run.state["summary"], facts=run.state["facts"], folded=run.end)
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
