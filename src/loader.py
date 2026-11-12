"""Functions for loading persisted retrievers, datasets, and query caches."""

import json
import pickle
from pathlib import Path
from typing import Any
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import ValidationError
from src.models import ChunkData, RagDataset, StudentSearchResults

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def save_chunks(
    chunks: list[ChunkData],
    processed_dir: Path = Path("data/processed"),
) -> None:
    """Save chunks as a lookup dictionary in processed_dir/chunks.json."""
    try:
        processed_dir.mkdir(parents=True, exist_ok=True)
        data = {
            (
                f"{c.file_path}:"
                f"{c.first_character_index}:{c.last_character_index}"
            ): c.model_dump()
            for c in chunks
        }
        with open(processed_dir / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError as err:
        print(f"Failed to save chunks.json: {err}")


def load_chunks(
    processed_dir: Path = Path("data/processed"),
) -> dict[str, ChunkData]:
    """Load the chunk lookup dictionary from processed_dir/chunks.json."""
    path = processed_dir / "chunks.json"
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return {k: ChunkData(**v) for k, v in raw.items()}
    except (OSError, json.JSONDecodeError, ValidationError):
        return {}


def load_retriever(processed_dir: Path) -> BM25Retriever | None:
    """Load the pickled BM25 retriever, or None if missing or unreadable."""
    path = processed_dir / "bm25.pkl"
    if not path.exists():
        print(f"Retriever not found at {path}. Run 'index' first.")
        return None
    try:
        with open(path, "rb") as f:
            retriever = pickle.load(f)
    except Exception as err:
        print(f"Failed to load retriever: {err}. Re-run 'index'.")
        return None
    if not isinstance(retriever, BM25Retriever):
        print(f"{path} is not a BM25 retriever. Re-run 'index'.")
        return None
    return retriever


def load_vector_store(processed_dir: Path) -> Chroma | None:
    """Load the persisted ChromaDB vector store, or None if missing."""
    path = processed_dir / "chroma"
    if not path.exists():
        print(
            f"Chroma index not found at {path}. "
            "Run 'index' with bonus enabled first."
        )
        return None
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        return Chroma(
            collection_name="vllm_chunks",
            embedding_function=embeddings,
            persist_directory=str(path),
        )
    except Exception as err:
        print(f"Failed to load Chroma index: {err}")
        return None


def load_hybrid_retriever(
    processed_dir: Path, k: int
) -> EnsembleRetriever | None:
    """Load BM25 + ChromaDB combined via EnsembleRetriever (hybrid RRF)."""
    bm25_retriever = load_retriever(processed_dir)
    if bm25_retriever is None:
        return None
    vector_store = load_vector_store(processed_dir)
    if vector_store is None:
        return None

    bm25_retriever.k = k
    chroma_retriever = vector_store.as_retriever(search_kwargs={"k": k})
    return EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever],
        weights=[0.5, 0.5],
    )


def get_retriever(
    processed_dir: Path, k: int, bonus: bool = False
) -> BM25Retriever | EnsembleRetriever | None:
    """Return the hybrid retriever (bonus=True) or BM25 retriever."""
    if bonus:
        return load_hybrid_retriever(processed_dir, k)
    retriever = load_retriever(processed_dir)
    if retriever is not None:
        retriever.k = k
    return retriever


def save_json_output(
    data: dict[str, Any], save_directory: str, filename: str, label: str
) -> None:
    """Save a dictionary as JSON to save_directory/filename."""
    out_dir = Path(save_directory)
    out_path = out_dir / filename
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"Saved {label} to {out_path}")
    except OSError as err:
        print(f"Failed to save {label} to {out_path}: {err}")


def load_cache(processed_dir: Path) -> dict[str, Any]:
    """Load the persisted query/answer cache from cache.json."""
    path = processed_dir / "cache.json"
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return dict(data) if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_cache(cache: dict[str, Any], processed_dir: Path) -> None:
    """Persist the query/answer cache to processed_dir/cache.json."""
    try:
        processed_dir.mkdir(parents=True, exist_ok=True)
        with open(processed_dir / "cache.json", "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except OSError as err:
        print(f"Failed to save cache: {err}")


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


def load_search_results(
    results_path: Path,
) -> StudentSearchResults | None:
    """Load and validate a StudentSearchResults JSON file, or return None."""
    if not results_path.is_file():
        print(f"Search results not found at {results_path}.")
        return None
    try:
        with open(results_path, encoding="utf-8") as f:
            raw_data = json.load(f)
        return StudentSearchResults.model_validate(raw_data)
    except (OSError, json.JSONDecodeError, ValidationError) as err:
        print(f"Failed to load search results {results_path}: {err}")
        return None
