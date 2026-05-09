"""Standard RAG chain and sequential chain builders."""

from __future__ import annotations

import logging
from typing import Any

from langchain.chains import ConversationalRetrievalChain, LLMChain, SequentialChain
from langchain_anthropic import ChatAnthropic

from config import settings
from core.memory_manager import MemoryManager
from core.vector_store import VectorStoreManager
from core.prompt_templates import (
    CONDENSE_QUESTION_PROMPT,
    QA_PROMPT,
    TOPIC_EXTRACTION_PROMPT,
    SEQUENTIAL_ANSWER_PROMPT,
)

logger = logging.getLogger(__name__)


class ChainBuilder:
    """Builds and runs LangChain chains for RAG and sequential reasoning."""

    def __init__(
        self,
        vector_store: VectorStoreManager,
        memory: MemoryManager,
    ):
        self._vs = vector_store
        self._memory = memory
        self._llm = ChatAnthropic(
                model=settings.llm_model,
                anthropic_api_key=settings.anthropic_api_key,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
        self._rag_chain: ConversationalRetrievalChain | None = None

    # ------------------------------------------------------------------ #
    # Standard RAG chain                                                   #
    # ------------------------------------------------------------------ #

    def build_rag_chain(self) -> ConversationalRetrievalChain:
        """Build (or return cached) conversational RAG chain."""
        if self._rag_chain is None:
            self._rag_chain = ConversationalRetrievalChain.from_llm(
                llm=self._llm,
                retriever=self._vs.as_retriever(),
                memory=self._memory.memory,
                condense_question_prompt=CONDENSE_QUESTION_PROMPT,
                combine_docs_chain_kwargs={"prompt": QA_PROMPT},
                return_source_documents=True,
                output_key="answer",
                verbose=False,
            )
            logger.info("RAG chain built.")
        return self._rag_chain

    def ask(self, question: str) -> dict[str, Any]:
        """
        Run a question through the RAG chain.

        Returns a dict with keys:
          - answer: str
          - source_documents: list[Document]
        """
        chain = self.build_rag_chain()
        result = chain.invoke({"question": question})
        result["sources"] = self._extract_sources(result.get("source_documents", []))
        logger.info("RAG answer generated for: '%s'", question[:80])
        return result

    # ------------------------------------------------------------------ #
    # Sequential chain (topic extraction → retrieval → answer)            #
    # ------------------------------------------------------------------ #

    def build_sequential_chain(self) -> SequentialChain:
        """
        Two-step chain:
          1. Extract topics from the question (LLMChain)
          2. Answer using topics + retrieved context (LLMChain)
        """
        topic_chain = LLMChain(
            llm=self._llm,
            prompt=TOPIC_EXTRACTION_PROMPT,
            output_key="topics",
        )
        answer_chain = LLMChain(
            llm=self._llm,
            prompt=SEQUENTIAL_ANSWER_PROMPT,
            output_key="answer",
        )
        return SequentialChain(
            chains=[topic_chain, answer_chain],
            input_variables=["question", "context"],
            output_variables=["topics", "answer"],
            verbose=False,
        )

    def ask_sequential(self, question: str) -> dict[str, Any]:
        """
        Run a question through the sequential chain.
        Retrieval is done between step 1 and step 2.
        """
        # Step 1 — extract topics (uses only LLM, no retrieval yet)
        topic_chain = LLMChain(
            llm=self._llm,
            prompt=TOPIC_EXTRACTION_PROMPT,
            output_key="topics",
        )
        topics_result = topic_chain.invoke({"question": question})
        topics = topics_result["topics"]

        # Step 2 — retrieve context using enriched query
        enriched_query = f"{question} {topics}"
        docs = self._vs.similarity_search(enriched_query)
        context = "\n\n".join(d.page_content for d in docs)

        # Step 3 — generate final answer
        answer_chain = LLMChain(
            llm=self._llm,
            prompt=SEQUENTIAL_ANSWER_PROMPT,
            output_key="answer",
        )
        answer_result = answer_chain.invoke(
            {"topics": topics, "context": context, "question": question}
        )

        return {
            "answer": answer_result["answer"],
            "topics": topics,
            "source_documents": docs,
            "sources": self._extract_sources(docs),
        }

    # ------------------------------------------------------------------ #
    # Utility                                                              #
    # ------------------------------------------------------------------ #

    def invalidate_cache(self) -> None:
        """Force chain rebuild on next call (e.g. after adding documents)."""
        self._rag_chain = None

    def _extract_sources(self, docs: list) -> list[str]:
        """Extract unique source filenames from retrieved documents."""
        seen = set()
        sources = []
        for doc in docs:
            src = doc.metadata.get("source", "Unknown")
            if src not in seen:
                seen.add(src)
                sources.append(src)
        return sources
    
    def update_memory(self, memory: MemoryManager) -> None:
        """Swap in a new memory object and invalidate the cached chain."""
        self._memory = memory
        self.invalidate_cache()
        
