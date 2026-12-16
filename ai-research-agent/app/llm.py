"""LLM and embedding factories (OpenAI or any OpenAI-compatible provider, e.g. Ollama)."""
from functools import lru_cache

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import settings


@lru_cache(maxsize=4)
def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    settings.require_llm_key()
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=temperature,
        max_retries=3,
        timeout=600,  # local models are slower
    )


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    settings.require_llm_key()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        max_retries=3,
        check_embedding_ctx_length=False,  # needed for non-OpenAI providers
    )
