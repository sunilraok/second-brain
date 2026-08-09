import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

NOTES_DIR = Path(os.getenv("NOTES_DIR", "./data/sample_notes")).resolve()
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "./chroma_db")).resolve()
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "second_brain_notes")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Fully local answer generation via Ollama -- no API key, nothing leaves the machine.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))

# Chroma phones home anonymized usage telemetry by default; opt out before
# any chromadb import happens, belt-and-suspenders with client_settings in store.py.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
