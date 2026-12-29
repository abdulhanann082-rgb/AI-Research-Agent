"""Chroma-backed vector store, one collection per research session (RAG)."""
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.llm import get_embeddings

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=120,
)


def get_store(session_id: str) -> Chroma:
    return Chroma(
        collection_name=f"research_{session_id}",
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_dir,
    )


def add_document(store: Chroma, text: str, metadata: dict) -> int:
    chunks = _splitter.split_documents(
        [Document(page_content=text, metadata=metadata)]
    )
    if chunks:
        store.add_documents(chunks)
    return len(chunks)


def retrieve(
    store: Chroma,
    query: str,
    k: int | None = None,
) -> list[Document]:
    return store.similarity_search(
        query,
        k=k or settings.retrieval_k,
    )


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[S{d.metadata.get('source_id')}] {d.page_content}"
        for d in docs
    )


def delete_store(session_id: str) -> None:
    """Delete the Chroma collection belonging to one research session."""
    store = get_store(session_id)
    store.delete_collection()