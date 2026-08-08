import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

NOTES_DIR = Path(os.getenv("NOTES_DIR", "./data/sample_notes")).resolve()
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "./chroma_db")).resolve()
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "second_brain_notes")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))

# Chroma phones home anonymized usage telemetry by default; opt out before
# any chromadb import happens, belt-and-suspenders with client_settings in store.py.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
