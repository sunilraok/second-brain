from langchain_huggingface import HuggingFaceEmbeddings

from second_brain import config


def get_embeddings() -> HuggingFaceEmbeddings:
    """Local, on-device embedding model -- no network call, no data leaves the machine."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
