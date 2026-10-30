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


def build_retriever(chunks: list[ChunkData]) -> BM25Retriever:
    "convert chunks to langchane document and git the retriever"
    docs = [Document(page_content=chunk.content,
                     metadata=chunk.model_dump())
            for chunk in chunks]

    return BM25Retriever.from_documents(docs)


def save_retriever(retriever: BM25Retriever, processed_dir: Path) -> None:
    """Pickle the built BM25 retriever so search can skip rebuilding it."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    with open(processed_dir / "bm25.pkl", "wb") as f:
        pickle.dump(retriever, f)


def load_retriever(processed_dir: Path) -> BM25Retriever | None:
    """Load the pickled BM25 retriever, or None if missing or unreadable."""
    path = processed_dir / "bm25.pkl"
    if not path.exists():
        print(f"Retriever not found at {path}. Run 'index' first.")
        return None
    try:
        # pickle is only safe because this file is written by our own index
        with open(path, "rb") as f:
            retriever = pickle.load(f)
    # broad on purpose: a bad pickle can raise almost any exception type
    except Exception as err:
        print(f"Failed to load retriever: {err}. Re-run 'index'.")
        return None
    if not isinstance(retriever, BM25Retriever):
        print(f"{path} is not a BM25 retriever. Re-run 'index'.")
        return None
    return retriever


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


def load_dataset(dataset_path: Path) -> RagDataset | None:
    """Load and validate a RagDataset JSON file, or return None on error."""
    if not dataset_path.is_file():
        print(f"Dataset not found at {dataset_path}.")
        return None
    try:
        with open(dataset_path, encoding="utf-8") as f:
            raw_data = json.load(f)
        return RagDataset.model_validate(raw_data)
    except (OSError, json.JSONDecodeError, ValidationError) as err:
        print(f"Failed to load dataset {dataset_path}: {err}")
        return None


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