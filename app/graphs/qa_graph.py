from typing import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from app.core.config import get_settings
from app.retrieval.hybrid import hybrid_retrieve
from app.retrieval.reranker import rerank
from app.storage.in_memory import ChunkRecord, document_store


class QAState(TypedDict, total=False):
    document_id: str
    question: str
    top_k: int
    candidates: list[tuple[ChunkRecord, float]]
    sources: list[tuple[ChunkRecord, float]]
    answer: str
    error: str


async def retrieve(state: QAState) -> QAState:
    document = await document_store.get_document(state["document_id"])
    if document is None:
        raise ValueError("Unknown document_id.")
    candidates = await hybrid_retrieve(document, state["question"], state.get("top_k"))
    state["candidates"] = candidates
    return state


async def rerank_sources(state: QAState) -> QAState:
    top_k = state.get("top_k") or get_settings().rerank_top_k
    state["sources"] = await rerank(state["question"], state["candidates"], top_k)
    return state


async def answer_with_gemini(state: QAState) -> QAState:
    settings = get_settings()
    api_key = settings.resolved_gemini_api_key()
    if not api_key:
        raise ValueError("Gemini API key is missing.")

    context = "\n\n".join(
        f"Source {index + 1} metadata={chunk.metadata}\n{chunk.content}"
        for index, (chunk, _) in enumerate(state["sources"])
    )
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=api_key,
        temperature=0.1,
    )
    response = await llm.ainvoke(
        [
            SystemMessage(
                content=(
                    "Answer only from the provided context. If the answer is not "
                    "supported by the context, say that the document does not contain it."
                )
            ),
            HumanMessage(
                content=f"Question: {state['question']}\n\nContext:\n{context}"
            ),
        ]
    )
    state["answer"] = str(response.content)
    return state


def build_qa_graph():
    graph = StateGraph(QAState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rerank", rerank_sources)
    graph.add_node("answer", answer_with_gemini)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


qa_graph = build_qa_graph()

