from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from second_brain import config
from second_brain.store import get_vectorstore

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about the user's personal "
    "notes. Use ONLY the provided context excerpts to answer. If the answer "
    "isn't in the context, say you don't know rather than guessing.\n\n"
    "Context:\n{context}"
)

_prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
)


def get_llm() -> ChatOllama:
    return ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0)


def retrieve(query: str, k: int | None = None) -> list[Document]:
    retriever = get_vectorstore().as_retriever(search_kwargs={"k": k or config.RETRIEVAL_K})
    return retriever.invoke(query)


def format_context(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(d.page_content for d in docs)


def source_names(docs: list[Document]) -> list[str]:
    return sorted({Path(d.metadata.get("source", "unknown")).name for d in docs})


def answer_question(query: str) -> tuple[str, list[str]]:
    docs = retrieve(query)
    chain = _prompt | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": format_context(docs), "question": query})
    return answer, source_names(docs)


def chat_turn(
    history: list[BaseMessage], query: str
) -> tuple[str, list[str], list[BaseMessage]]:
    """One turn of a simple multi-turn chat. Retrieval is re-run against the
    latest user message each turn (no history-aware query rewriting -- a
    starter-appropriate simplification)."""
    docs = retrieve(query)
    system = SystemMessage(content=SYSTEM_PROMPT.format(context=format_context(docs)))
    messages = [system, *history, HumanMessage(content=query)]

    response = get_llm().invoke(messages)

    history = [*history, HumanMessage(content=query), AIMessage(content=response.content)]
    return response.content, source_names(docs), history
