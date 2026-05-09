"""All prompt templates in one place."""

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate

# ------------------------------------------------------------------ #
# Standalone question condenser                                        #
# ------------------------------------------------------------------ #
CONDENSE_QUESTION_TEMPLATE = """Given the following conversation and a follow-up question,
rephrase the follow-up question to be a self-contained standalone question.
If the follow-up question is already standalone, return it unchanged.

Chat History:
{chat_history}

Follow-Up Question: {question}

Standalone Question:"""

CONDENSE_QUESTION_PROMPT = PromptTemplate(
    input_variables=["chat_history", "question"],
    template=CONDENSE_QUESTION_TEMPLATE,
)

# ------------------------------------------------------------------ #
# RAG answer prompt                                                    #
# ------------------------------------------------------------------ #
QA_SYSTEM_MESSAGE = """You are a helpful, precise assistant. Use ONLY the provided context
to answer the user's question. If the answer is not in the context, say so clearly —
do not make up information.

Context:
{context}"""

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", QA_SYSTEM_MESSAGE),
        ("human", "{question}"),
    ]
)

# ------------------------------------------------------------------ #
# Document summary prompt                                              #
# ------------------------------------------------------------------ #
SUMMARY_TEMPLATE = """Summarise the following document excerpt in 3-5 concise bullet points.
Focus on key facts, entities, and conclusions.

Document:
{text}

Summary:"""

SUMMARY_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=SUMMARY_TEMPLATE,
)

# ------------------------------------------------------------------ #
# Sequential chain: step 1 — extract key topics                       #
# ------------------------------------------------------------------ #
TOPIC_EXTRACTION_TEMPLATE = """From the following question, extract the main topics or
entities that should be searched for. Return a comma-separated list.

Question: {question}

Topics:"""

TOPIC_EXTRACTION_PROMPT = PromptTemplate(
    input_variables=["question"],
    template=TOPIC_EXTRACTION_TEMPLATE,
)

# ------------------------------------------------------------------ #
# Sequential chain: step 2 — final answer using topics + context      #
# ------------------------------------------------------------------ #
SEQUENTIAL_ANSWER_TEMPLATE = """You are an expert assistant. You have identified the
following key topics: {topics}

Using the retrieved context below, provide a comprehensive answer.

Context:
{context}

Original Question: {question}

Answer:"""

SEQUENTIAL_ANSWER_PROMPT = PromptTemplate(
    input_variables=["topics", "context", "question"],
    template=SEQUENTIAL_ANSWER_TEMPLATE,
)
