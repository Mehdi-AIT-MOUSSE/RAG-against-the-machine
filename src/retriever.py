from src.models import (
    ChunkData,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from pydantic import ValidationError
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from pathlib import Path
from tqdm import tqdm
import json
import pickle


def load_chunks(processed_dir) -> list[ChunkData]:
    """Load the persisted index from data/processed/ back into ChunkData objects."""
    
    path = processed_dir / "index.json"
    if not path.exists():
        print(f"Index not found at {path}. Run 'index' first.")
        return []
    try:

        with open(path) as f:
            raw_data = json.load(f)
        
    except (OSError, json.JSONDecodeError) as err:
        print(f"Failed to load index: {err}")
        return []
    
    chunks = []
    for entry in raw_data:
        try:
            chunks.append(ChunkData(**entry))
        except ValidationError as err:
            print(f"Skipping invalid entry: {err}")
    
    return chunks   

def split_camel(word: str) -> list[str]:
    """'HTTPServer2' -> ['HTTP', 'Server', '2']"""
    parts = []
    current = ""
    for i, ch in enumerate(word):
        if current:
            prev = word[i - 1]
            nxt = word[i + 1] if i + 1 < len(word) else ""
            if (
                (ch.isupper() and prev.islower())                  # fooBar -> foo | Bar
                or (ch.isupper() and prev.isupper() and nxt.islower())  # HTTPServer -> HTTP | Server
                or (ch.isdigit() != prev.isdigit())                # abc2 -> abc | 2
            ):
                parts.append(current)
                current = ""
        current += ch
    if current:
        parts.append(current)
    return parts

def tokenize_text(text: str) -> list[str]:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else " " for ch in text)
    tokens = []
    for raw in cleaned.split():
        candidates = [raw]
        for part in raw.split("_"):
            candidates.append(part)
            candidates.extend(split_camel(part))

        seen = set()
        for c in candidates:
            c = c.lower()
            if c and c not in seen:
                seen.add(c)
                tokens.append(c)
    return tokens

def build_retriever(chunks: list[ChunkData]) -> BM25Retriever:
    "convert chunks to langchane document and git the retriever"
    docs = [
        Document(
            page_content=(
                f"{chunk.file_path}\n{chunk.file_path}\n{chunk.content}"
            ),
            metadata=chunk.model_dump(),
        )
        for chunk in chunks
    ]

    return BM25Retriever.from_documents(docs, preprocess_func=tokenize_text)


def save_retriever(retriever: BM25Retriever, processed_dir: Path) -> None:
    """Pickle the built BM25 retriever so search can skip rebuilding it."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    with open(processed_dir / "bm25.pkl", "wb") as f:
        pickle.dump(retriever, f)


def search_chunks(query: str, retriever: BM25Retriever) -> list[MinimalSource]:
    """Run a query against the retriever, returning ranked MinimalSource results."""
    results = retriever.invoke(query)
    return [
        MinimalSource(
            file_path=doc.metadata["file_path"],
            first_character_index=doc.metadata["first_character_index"],
            last_character_index=doc.metadata["last_character_index"],
        )
        for doc in results
    ]


def search_on_dataset(
    dataset: RagDataset, retriever: BM25Retriever, k: int
) -> StudentSearchResults:
    """Run retrieval over every question in a RagDataset."""
    retriever.k = k
    results: list[MinimalSearchResults] = []
    for q in tqdm(dataset.rag_questions, desc="Searching dataset"):
        sources = (
            search_chunks(q.question, retriever)
            if k > 0 and q.question.strip()
            else []
        )
        results.append(
            MinimalSearchResults(
                question_id=q.question_id,
                question=q.question,
                retrieved_sources=sources,
            )
        )
    return StudentSearchResults(search_results=results, k=k)