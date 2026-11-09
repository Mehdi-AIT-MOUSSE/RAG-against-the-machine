"""Local FastAPI HTTP server for querying the RAG index and answers."""

from pathlib import Path
from fastapi import FastAPI, HTTPException
from src.generator import generate_answer, load_llm
from src.loader import (
    load_cache,
    load_hybrid_retriever,
    load_retriever,
    save_cache,
)
from src.models import MinimalAnswer, MinimalSource
from src.retriever import search_chunks

app = FastAPI(title="RAG Against the Machine API")
PROCESSED_DIR = Path("data/processed")


@app.get("/health")
def health() -> dict[str, str]:
    """Health-check endpoint."""
    return {"status": "ok"}


@app.get("/search", response_model=list[MinimalSource])
def search_endpoint(
    query: str, k: int = 5, bonus: bool = False
) -> list[MinimalSource]:
    """Retrieve the top-k source locations for a query."""
    q_str = query.strip()
    if not q_str or k <= 0:
        raise HTTPException(status_code=400, detail="Invalid query or k <= 0")

    cache_key = f"search:{k}:{q_str}"
    if bonus:
        cache = load_cache(PROCESSED_DIR)
        if cache_key in cache:
            return [MinimalSource(**s) for s in cache[cache_key]]

    retriever = (
        load_hybrid_retriever(PROCESSED_DIR, k)
        if bonus
        else load_retriever(PROCESSED_DIR)
    )
    if retriever is None:
        raise HTTPException(status_code=503, detail="Index not loaded")
    if not bonus:
        retriever.k = k  # type: ignore[union-attr]

    results = search_chunks(q_str, retriever, k=k)
    if bonus:
        cache = dict(load_cache(PROCESSED_DIR))
        cache[cache_key] = [r.model_dump() for r in results]
        save_cache(cache, PROCESSED_DIR)
    return results


@app.get("/answer", response_model=MinimalAnswer)
def answer_endpoint(
    query: str, k: int = 5, bonus: bool = False
) -> MinimalAnswer:
    """Retrieve top-k sources and generate a grounded answer."""
    q_str = query.strip()
    sources = search_endpoint(query=q_str, k=k, bonus=bonus)
    if not sources:
        raise HTTPException(status_code=404, detail="No sources retrieved")

    cache_key = f"answer:{k}:{q_str}"
    if bonus:
        cache = load_cache(PROCESSED_DIR)
        if cache_key in cache:
            return MinimalAnswer(
                question_id="api",
                question=q_str,
                retrieved_sources=sources,
                answer=str(cache[cache_key]),
            )

    llm = load_llm()
    if llm is None:
        raise HTTPException(status_code=503, detail="LLM failed to load")
    tokenizer, model = llm
    ans = generate_answer(q_str, sources, tokenizer, model)

    if bonus:
        cache = dict(load_cache(PROCESSED_DIR))
        cache[cache_key] = ans
        save_cache(cache, PROCESSED_DIR)

    return MinimalAnswer(
        question_id="api",
        question=q_str,
        retrieved_sources=sources,
        answer=ans,
    )
