"""Functions for loading persisted retrievers and question datasets."""

import json
import pickle
from pathlib import Path
from langchain_community.retrievers import BM25Retriever
from pydantic import ValidationError
from src.models import RagDataset, StudentSearchResults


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
