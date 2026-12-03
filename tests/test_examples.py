"""The examples in examples/ run, against a stub model.

examples/memory_chat.py is the code of the wiki page "Adding Memory to a Basic Chat", so
an API change that would make the page wrong fails here instead.
"""
import asyncio
import importlib.util
import logging
import pathlib

import pytest

from muninn import context

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NOTES = ("- The user asked how to rotate the deploy key.\n"
         "- The assistant pointed the user to the ops vault.\n"
         "Where things stand: the user is setting up deploys.")
FACTS = "- The user deploys with Ansible.\n- The user prefers short answers."


class StubLLM:
    """Answers every fold pass with NOTES and every extraction with FACTS, unless told
    to refuse: then a fold pass echoes the conversation back, which the gate rejects."""

    def __init__(self, window=8192, refuse=False, reply="Sure, noted."):
        self.window, self.refuse, self.reply = window, refuse, reply
        self.calls = []

    def max_context(self):
        return self.window

    async def chat(self, messages, max_tokens):
        self.calls.append(("chat", messages))
        return self.reply

    async def generate(self, prompt, params):
        self.calls.append(("generate", prompt))
        if "List facts" in prompt:
            return FACTS
        return "Where things stand: the user is setting up deploys."

    async def generate_full(self, prompt, params):
        self.calls.append(("fold", prompt))
        if self.refuse:
            return "User: how do I rotate the key?\nAssistant: Sure, noted.", False
        return NOTES, False


def _talk(chat, n):
    async def go():
        for i in range(n):
            await chat.send(f"Question {i}: how do I rotate the deploy key on host {i}?")
    asyncio.run(go())


def test_memory_chat_folds_all_but_the_newest_turns(tmp_path):
    ex = _load("memory_chat")
    chat = ex.MemoryChat(StubLLM(), ex.Store(tmp_path), "eli")
    _talk(chat, 10)
    mem = chat.mem
    assert len(mem["history"]) == 20
    assert mem["folded"] == 20 - ex.KEEP_TURNS
    assert "ops vault" in mem["summary"] and mem["summary"].rstrip().splitlines()[-1].startswith(
        "Where things stand:")
    # every pass extracted the same two facts; they are stored once
    assert mem["facts"] == ["The user deploys with Ansible.", "The user prefers short answers."]


def test_memory_survives_into_a_new_session(tmp_path):
    ex = _load("memory_chat")
    _talk(ex.MemoryChat(StubLLM(), ex.Store(tmp_path), "eli"), 10)

    again = ex.MemoryChat(StubLLM(), ex.Store(tmp_path), "eli")
    prompt = again.build_prompt("What did we decide about keys last time?")
    system = prompt[0]["content"]
    assert "What you know about the user:\n- The user deploys with Ansible." in system
    assert "Earlier conversations:" in system and "ops vault" in system
    # the unfolded turns come back verbatim, then the new message
    assert len(prompt) == 1 + ex.KEEP_TURNS + 1
    assert prompt[-1] == {"role": "user", "content": "What did we decide about keys last time?"}

    other = ex.MemoryChat(StubLLM(), ex.Store(tmp_path), "sam")
    assert other.build_prompt("hi")[0]["content"] == ex.SYSTEM


def test_a_refused_fold_changes_nothing(tmp_path, caplog):
    ex = _load("memory_chat")
    chat = ex.MemoryChat(StubLLM(refuse=True), ex.Store(tmp_path), "eli")
    with caplog.at_level(logging.WARNING, logger="chat"):
        _talk(chat, 8)
    assert chat.mem["folded"] == 0 and chat.mem["summary"] == "" and chat.mem["facts"] == []
    assert len(chat.mem["history"]) == 16                       # nothing is lost either
    assert "fold stopped at turn 0: refused" in caplog.text


@pytest.mark.parametrize("window", [2048, 8192])
def test_no_turn_is_in_neither_the_summary_nor_the_prompt(tmp_path, window):
    ex = _load("memory_chat")
    chat = ex.MemoryChat(StubLLM(window=window, reply="word " * 400), ex.Store(tmp_path), "eli")
    _talk(chat, 6)                        # long replies: a small window can't hold 12 of them
    mem = chat.mem
    if window == 2048:
        assert mem["folded"] > len(mem["history"]) - ex.KEEP_TURNS   # folded past KEEP_TURNS
    prompt = chat.build_prompt("and the staging host?")
    used = sum(context.message_tokens(m) for m in prompt)
    assert used <= window - context.reply_reserve(ex.REPLY_TOKENS)
    # every unfolded message is in the prompt, then the new one
    assert prompt[1:-1] == mem["history"][mem["folded"]:]
    assert prompt[-1]["content"] == "and the staging host?"


def test_a_refused_fold_is_not_retried_every_turn(tmp_path):
    ex = _load("memory_chat")
    llm = StubLLM(refuse=True)
    chat = ex.MemoryChat(llm, ex.Store(tmp_path), "eli")
    _talk(chat, 12)
    tries = [c for c in llm.calls if c[0] == "fold"]
    # due from the 7th exchange on (6 calls if retried every turn); retried every RETRY_AFTER messages
    assert len(tries) == 2


def test_store_refuses_a_user_id_that_is_a_path(tmp_path):
    ex = _load("memory_chat")
    with pytest.raises(ValueError):
        ex.Store(tmp_path).load("../outside")


def test_basic_chat_runs_and_folds():
    ex = _load("basic_chat")
    chat = ex.Chat(StubLLM(reply="ok " * 300))

    async def go():
        for _ in range(20):
            await chat.send("q" * 200)
    asyncio.run(go())
    assert chat.summary and any(c[0] == "generate" for c in chat.llm.calls)
    assert len(chat.history) < 40                    # the fold replaced the oldest turns
