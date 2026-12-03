"""A basic chat with a summary fold and no memory system: the "before" of the wiki page
"Adding Memory to a Basic Chat". Kept to show what breaks; see memory_chat.py for the fix.

`llm` needs `await chat(messages, max_tokens)` and `await generate(prompt, params)`.
"""

SYSTEM = "You are a helpful assistant."
MAX_HISTORY_CHARS = 12000     # about 3,000 tokens
KEEP_TURNS = 6


def render(msgs):
    return "\n".join(f"{m['role'].title()}: {m['content']}" for m in msgs)


class Chat:
    def __init__(self, llm):
        self.llm = llm
        self.history = []          # this session's turns
        self.summary = ""          # this session's summary

    async def send(self, user_text):
        self.history.append({"role": "user", "content": user_text})
        if len(render(self.history)) > MAX_HISTORY_CHARS and len(self.history) > KEEP_TURNS:
            await self.fold()
        system = SYSTEM
        if self.summary:
            system += f"\n\nSummary of the conversation so far:\n{self.summary}"
        reply = await self.llm.chat([{"role": "system", "content": system}, *self.history],
                                    max_tokens=400)
        self.history.append({"role": "assistant", "content": reply})
        return reply

    async def fold(self):
        old, self.history = self.history[:-KEEP_TURNS], self.history[-KEEP_TURNS:]
        transcript = render(old)[-MAX_HISTORY_CHARS:]
        self.summary = await self.llm.generate(
            "Summarize the conversation in under 300 words.\n\n"
            f"Previous summary:\n{self.summary}\n\nConversation:\n{transcript}",
            {"max_length": 400})
