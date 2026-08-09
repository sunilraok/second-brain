# second-brain

A starter personal knowledge assistant: fully local retrieval-augmented
generation (RAG) over your own markdown notes, built with
[LangChain](https://python.langchain.com), local embeddings, and a local
[Ollama](https://ollama.com) model. No API key, no cloud calls — everything
runs on your machine.

Ask questions like *"what did I decide about SMS notifications at the Q3
planning meeting?"* and get an answer grounded in your own notes, with
citations back to the source files.

## Requirements

- Python 3.10+ (macOS system Python is 3.9 and won't work — install a newer
  version, e.g. `brew install python@3.12`)
- [Ollama](https://ollama.com), running locally with a model pulled

## Setup

```bash
# Install and start Ollama, and pull a model
brew install ollama
brew services start ollama
ollama pull qwen3.5:9b

# Set up the Python project
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Nothing needs to be filled in — the defaults in `.env.example` already point
at the local Ollama model you just pulled.

## Quickstart

Runs out of the box against the bundled fake sample notes in
`data/sample_notes/`:

```bash
second-brain ingest
second-brain ask "what did the team decide about SMS notifications?"
second-brain chat
```

## Pointing it at your real notes

Set `NOTES_DIR` in `.env` to wherever your real notes live, e.g.:

```dotenv
NOTES_DIR=./data/notes
```

Then re-index:

```bash
second-brain ingest
```

`data/notes/` is gitignored — anything you put there stays local and is
never committed.

## Privacy

This repo is public. Here's exactly what is and isn't:

**Public (committed to the repo):**
- All the code
- `data/sample_notes/` — a handful of clearly fake demo notes, so anyone
  cloning the repo can run it immediately

**Private (never committed — gitignored):**
- `data/notes/` — wherever your real notes live
- `chroma_db/` — the persisted vector index. Embeddings can leak fragments
  of the original text, so this is treated as sensitive even though it
  isn't human-readable.
- `.env` — your local configuration (no secrets by default, since there's
  no API key, but kept gitignored in case you add one for a different LLM
  backend later)

**Fully local, stated plainly:** both stages of this app run entirely on
your machine. `second-brain ingest` generates embeddings locally via
`sentence-transformers` — no note content is sent anywhere. `second-brain
ask`/`chat` generates answers via a local Ollama model — your question and
the retrieved note excerpts stay on-device too; nothing is sent to any
third-party API. This is different from most "AI over your notes" tools,
which typically call a hosted LLM to generate the final answer even if
indexing is local.

**Trade-off:** local models are smaller and slower than hosted frontier
models like Claude, so answer quality will be noticeably lower on hard
questions. If you'd rather have better answers and don't mind a small
amount of retrieved-excerpt data leaving the machine at answer time, it's a
small change to swap `ChatOllama` in `src/second_brain/qa.py` for a hosted
provider's chat model (e.g. `ChatAnthropic`) — see LangChain's
[chat model integrations](https://python.langchain.com/docs/integrations/chat/)
for options.

## How it works

1. `ingest` walks `NOTES_DIR`, loads every `.md`/`.txt` file, splits it into
   overlapping chunks, embeds each chunk locally, and persists the result to
   a local Chroma vector store.
2. `ask`/`chat` embeds your question, retrieves the most relevant chunks
   from Chroma, and sends them to a local Ollama model along with your
   question to generate a grounded answer, citing the source files.

## Project structure

```
second-brain/
├── data/
│   ├── notes/            # your real notes (gitignored)
│   └── sample_notes/     # demo notes (committed)
├── chroma_db/             # vector index (gitignored, created by `ingest`)
└── src/second_brain/
    ├── config.py           # env-driven settings
    ├── embeddings.py       # local HuggingFace embeddings
    ├── store.py             # Chroma vector store
    ├── ingest.py             # load -> split -> embed -> persist
    ├── qa.py                  # retrieval + RAG chain (local Ollama model)
    └── cli.py                  # `second-brain ingest/ask/chat`
```

## License

MIT
