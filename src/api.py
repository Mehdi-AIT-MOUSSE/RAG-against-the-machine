"""Local FastAPI HTTP server for querying the RAG index and answers."""

from fastapi import FastAPI, HTTPException
from src.__main__ import RagCLI
from src.models import MinimalSource

app = FastAPI(title="RAG Against the Machine API")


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
    return RagCLI(bonus=bonus)._search(q_str, k=k)


@app.get("/answer")
def answer_endpoint(
    query: str, k: int = 5, bonus: bool = False
) -> str:
    """Retrieve top-k sources and generate a grounded answer."""
    q_str = query.strip()
    if not q_str or k <= 0:
        raise HTTPException(status_code=400, detail="Invalid query or k <= 0")

    ans = RagCLI(bonus=bonus).answer(q_str, k=k)
    if not ans:
        raise HTTPException(status_code=503, detail="LLM failed to load")

    return ans
