"""The integration example in README.md runs, against a fake LLM.

The block is executed exactly as written, so a signature change that would make
the README wrong fails here instead.
"""
import asyncio
import pathlib
import re
from types import SimpleNamespace

from muninn.models import Relationship

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"


def _example() -> dict:
    text = README.read_text()
    section = text[text.index("## Plugging in an app"):]
    code = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    namespace: dict = {}
    exec(compile(code, "README.md example", "exec"), namespace)
    return namespace


class FakeLLM:
    """First fold pass is cut off mid-line with no stand line; the repair call answers it."""

    def __init__(self):
        self.calls = []

    async def generate_answer_full(self, prompt, params):
        self.calls.append("fold")
        return ("Here is the updated memory:\n- Eli came home late.\n- They talked about Ork", True)

    async def generate_answer(self, prompt, params):
        self.calls.append("stand")
        return "Where things stand: Mira and Eli are on the sofa."


def _render(msgs):
    return "\n".join(f"{m.speaker}: {m.text}" for m in msgs)


def test_build_prompt_fits_the_window(tmp_path):
    ex = _example()
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "word " * 300}
               for i in range(40)]
    rel = Relationship(trust=40, affection=45)
    messages, dropped = ex["build_prompt"]("You are Mira.", history, rel, "hello there Mira",
                                           tmp_path / "x.vec.npz", 4096, 220)
    assert messages[0]["role"] == "system" and "Relationship between Mira and Eli" in messages[0]["content"]
    assert dropped > 0 and messages[-1] == history[-1]          # newest turn always kept


def test_fold_memory_keeps_notes_and_repairs_the_stand_line():
    ex = _example()
    turns = [SimpleNamespace(speaker="Eli" if i % 2 == 0 else "Mira", text=f"turn {i}")
             for i in range(20)]
    llm = FakeLLM()
    memory, done = asyncio.run(ex["fold_memory"](llm, turns, 0, 12, _render, 8192))
    assert memory == "- Eli came home late.\nWhere things stand: Mira and Eli are on the sofa."
    assert done == 12 and llm.calls == ["fold", "stand"]
