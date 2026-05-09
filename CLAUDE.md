# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- Python 3.13, virtual environment at `.venv/`
- Activate: `.venv\Scripts\activate`
- Dependencies: `pip install -r requirements.txt`

## Commands

```bash
# Run the app
streamlit run ui/app.py

# Run all tests
pytest tests/ -v

# Run a single test
pytest tests/test_document_processor.py::test_process_file_returns_chunks -v
```

## Architecture

The pipeline is: **upload → chunk → embed → FAISS → retrieve → LLM → answer**.

### Configuration
`config/settings.py` is a `pydantic-settings` `BaseSettings` class. It reads from `.env` and auto-creates `data/faiss_index/` and `data/metadata/` on first import. All modules import the singleton via `from config import settings`.

### Core layer (`core/`)
| Module | Class | Responsibility |
|---|---|---|
| `document_processor.py` | `DocumentProcessor` | Loads PDF/DOCX/TXT/MD, splits with `RecursiveCharacterTextSplitter`, writes per-document JSON metadata to `data/metadata/{md5}.json` |
| `vector_store.py` | `VectorStoreManager` | Wraps a FAISS index persisted at `data/faiss_index/`. Uses OpenAI `text-embedding-3-small`. Lazy-loads on first search. `delete_document()` operates on `_store.docstore._dict` internals. |
| `memory_manager.py` | `MemoryManager` | Hot-swappable between `"buffer"` (`ConversationBufferMemory`) and `"summary"` (`ConversationSummaryBufferMemory`). `memory_key` is hardcoded to `"chat_history"`. |
| `chains.py` | `ChainBuilder` | Two chain modes: (1) `ConversationalRetrievalChain` — standard condense-then-retrieve-then-answer; (2) sequential — topic extraction → enriched retrieval → answer. Call `invalidate_cache()` after adding documents. |
| `prompt_templates.py` | — | All prompt templates: `CONDENSE_QUESTION_PROMPT`, `QA_PROMPT`, `TOPIC_EXTRACTION_PROMPT`, `SEQUENTIAL_ANSWER_PROMPT`. |

### UI layer (`ui/`)
`ui/app.py` is the Streamlit entry point. `DocumentProcessor` and `VectorStoreManager` are singletons via `@st.cache_resource`. `MemoryManager` and `ChainBuilder` live in `st.session_state`. The app has three tabs: **Chat**, **Documents**, **Analytics**, each rendered by a component in `ui/components/`.

### Data flow for uploads
`process_upload()` writes a temp file to `data/_tmp_{filename}`, calls `process_file()`, then deletes it. The resulting chunks go to `VectorStoreManager.add_documents()`, which always calls `save()` after indexing.

## Key settings (all overridable via `.env`)

| Setting | Default | Notes |
|---|---|---|
| `LLM_MODEL` | `gpt-4o-mini` | |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Changing this invalidates the existing FAISS index |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Changing these only affects newly ingested documents |
| `TOP_K` | `4` | Retrieved chunks per query |
| `MEMORY_TYPE` | `"buffer"` | `"summary"` triggers extra LLM calls to compress history |
