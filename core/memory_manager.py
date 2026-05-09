"""Conversation memory: buffer and summary strategies."""

from __future__ import annotations

from langchain.memory import ConversationBufferMemory, ConversationSummaryBufferMemory
from langchain_anthropic import ChatAnthropic

from config import settings


class MemoryManager:
    """
    Factory + thin wrapper for LangChain conversation memory.

    Supports:
      - "buffer"  → ConversationBufferMemory (fast, no extra LLM calls)
      - "summary" → ConversationSummaryBufferMemory (compresses old turns)
    """

    def __init__(self, memory_type: str | None = None):
        self._memory_type = memory_type or settings.memory_type
        self._memory = self._build()

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    @property
    def memory(self):
        """Return the underlying LangChain memory object."""
        return self._memory

    @property
    def memory_type(self) -> str:
        return self._memory_type

    @property
    def memory_key(self) -> str:
        return "chat_history"

    def add_user_message(self, message: str) -> None:
        self._memory.chat_memory.add_user_message(message)

    def add_ai_message(self, message: str) -> None:
        self._memory.chat_memory.add_ai_message(message)

    def get_history(self) -> list[dict]:
        """Return chat history as a list of {role, content} dicts."""
        messages = self._memory.chat_memory.messages
        return [
            {
                "role": "human" if m.type == "human" else "ai",
                "content": m.content,
            }
            for m in messages
        ]

    def clear(self) -> None:
        """Wipe conversation history."""
        self._memory.clear()

    def switch_type(self, memory_type: str) -> None:
        """Hot-swap the memory strategy (clears history)."""
        self._memory_type = memory_type
        self._memory = self._build()

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _build(self):
        common_kwargs = dict(
            memory_key=self.memory_key,
            return_messages=True,
            output_key="answer",
        )
        if self._memory_type == "summary":
            llm = ChatAnthropic(
                model=settings.llm_model,
                anthropic_api_key=settings.anthropic_api_key,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
            return ConversationSummaryBufferMemory(
                llm=llm,
                max_token_limit=settings.max_token_limit,
                **common_kwargs,
            )
        # Default: buffer
        return ConversationBufferMemory(**common_kwargs)
    
    # get_info can be used to display memory stats in the UI, e.g. current type and message count
    def get_info(self) -> dict:
        """Return metadata about current memory state."""
        info = {
            "type": self._memory_type,
            "message_count": len(self._memory.chat_memory.messages),
        }
        if hasattr(self._memory, "moving_summary_buffer"):
            info["summary"] = self._memory.moving_summary_buffer
        return info
