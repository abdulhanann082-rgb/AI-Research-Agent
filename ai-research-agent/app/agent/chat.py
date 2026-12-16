"""Follow-up Q&A over a finished report using RAG + conversation history."""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent import prompts
from app.llm import get_llm
from app.rag.vector_store import format_context, get_store, retrieve


def answer_followup(session_id: str, question: str, report: str, history: list[dict]) -> str:
    docs = retrieve(get_store(session_id), question)
    messages = [
        SystemMessage(
            content=f"{prompts.CHAT_SYSTEM}\n\nREPORT:\n{report[:8000]}\n\nCONTEXT:\n{format_context(docs)}"
        )
    ]
    for turn in history[-8:]:
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        messages.append(cls(content=turn["content"]))
    messages.append(HumanMessage(content=question))
    return get_llm().invoke(messages).content
