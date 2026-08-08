import shutil

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from second_brain import config
from second_brain.store import get_vectorstore


def load_documents() -> list[Document]:
    """Load every .md/.txt file under NOTES_DIR into a Document, tagging each
    with its source path so answers can cite where they came from."""
    documents = []
    for pattern in ("**/*.md", "**/*.txt"):
        for path in sorted(config.NOTES_DIR.glob(pattern)):
            text = path.read_text(encoding="utf-8")
            documents.append(Document(page_content=text, metadata={"source": str(path)}))
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def run_ingest() -> int:
    """(Re)build the vector index from scratch. Wipe-and-rebuild rather than
    incremental upsert -- simplest correct behavior for a starter, and avoids
    stale chunks from deleted/renamed/edited files."""
    if config.CHROMA_DIR.exists():
        shutil.rmtree(config.CHROMA_DIR)

    documents = load_documents()
    if not documents:
        return 0

    chunks = split_documents(documents)
    get_vectorstore().add_documents(chunks)
    return len(chunks)
