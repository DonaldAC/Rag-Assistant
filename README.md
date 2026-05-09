# RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot built with LangChain, FAISS, and Streamlit, powered by Anthropic Claude and local sentence-transformer embeddings.

## Features

- **Multi-format ingestion** — PDF, DOCX, TXT files via drag-and-drop
- **Persistent vector store** — FAISS index saved to disk between sessions
- **Local embeddings** — `all-MiniLM-L6-v2` via sentence-transformers (no API cost)
- **Conversation memory** — Buffer memory with optional summarisation fallback
- **Analytics dashboard** — Retrieval scores, document coverage

## Quickstart

### 1. Clone and enter the project

```bash
git clone <repo-url>
cd rag_assistant
```

### 2. Create and activate a virtual environment

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Anthropic API key

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=sk-ant-...
```

### 5. Launch the app

```bash
streamlit run ui/app.py
```

## Project Structure

```
rag_assistant/
├── config/          # Centralised settings (paths, models, params)
├── core/            # Business logic (processor, vector store, chains)
├── ui/              # Streamlit app + component widgets
├── data/            # Auto-created FAISS index + metadata cache
└── tests/           # Unit tests
```

## Configuration

All tuneable parameters live in [config/settings.py](config/settings.py) and can be overridden via `.env`.

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Your Anthropic API key (required) |
| `LLM_MODEL` | `claude-haiku-4-5-20251001` | Anthropic model name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local sentence-transformer model |
| `CHUNK_SIZE` | `1000` | Character chunk size for splitting |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K` | `4` | Retrieved chunks per query |
| `MEMORY_TYPE` | `"buffer"` | `"buffer"` or `"summary"` |

## Running Tests

```bash
pytest tests/ -v
```
