import chromadb.config
from langchain_chroma import Chroma

from second_brain import config
from second_brain.embeddings import get_embeddings


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        client_settings=chromadb.config.Settings(anonymized_telemetry=False),
    )
