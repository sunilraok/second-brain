# second-brain

A starter personal knowledge assistant: retrieval-augmented generation (RAG)
over your own markdown notes, built with [LangChain](https://python.langchain.com),
local embeddings, and Claude.

Ask questions like *"what did I decide about SMS notifications at the Q3
planning meeting?"* and get an answer grounded in your own notes, with
citations back to the source files.

## Requirements

- Python 3.10+ (macOS system Python is 3.9 and won't work — install a newer
  version, e.g. `brew install python@3.12`)
- An [Anthropic API key](https://console.anthropic.com/)

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env   # then fill in ANTHROPIC_API_KEY
```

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
- `.env` — your API key

**Two-stage privacy model, stated plainly:**

- `second-brain ingest` runs entirely on-device — embeddings are generated
  locally via `sentence-transformers`, no note content is sent anywhere for
  indexing.
- `second-brain ask` / `chat` **does** send data externally: the top few
  retrieved excerpts relevant to your specific question (not your whole
  vault) are sent to Anthropic's API as part of the prompt, because that's
  what generates the answer. Local embeddings protect the indexing step,
  not the generation step — that's a trade-off inherent to using a hosted
  LLM for answers, not something this starter tries to hide.

## How it works

1. `ingest` walks `NOTES_DIR`, loads every `.md`/`.txt` file, splits it into
   overlapping chunks, embeds each chunk locally, and persists the result to
   a local Chroma vector store.
2. `ask`/`chat` embeds your question, retrieves the most relevant chunks
   from Chroma, and sends them to Claude along with your question to
   generate a grounded answer, citing the source files.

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
    ├── qa.py                  # retrieval + RAG chain
    └── cli.py                  # `second-brain ingest/ask/chat`
```

## License

MIT
