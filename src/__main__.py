"""Command-line interface for the RAG pipeline built with Python Fire."""

from pathlib import Path
from typing import Any
import fire
from src.evaluator import evaluate_search_results, validate_student_sources
from src.generator import answer_on_dataset, generate_answer, load_llm
from src.indexing import build_index
from src.loader import (
    get_retriever,
    load_cache,
    load_dataset,
    load_search_results,
    save_cache,
    save_json_output,
)
from src.models import ChunkData, MinimalSource
from src.retriever import search_chunks, search_on_dataset


def parse_positive_int(value: Any, name: str = "k") -> int | None:
    """Convert value to a positive int, or print an error and return None."""
    try:
        num = int(value)
    except (ValueError, TypeError):
        print(f"{name} must be a valid integer")
        return None
    if num <= 0:
        print(f"{name} must be > 0: no results.")
        return None
    return num


class RagCLI:
    """Command-line interface for the RAG pipeline."""

    def __init__(self, bonus: bool = False) -> None:
        """Initialize default paths and bonus mode toggle."""
        self.raw_dir = Path("data/raw")
        self.processed_dir = Path("data/processed")
        self.bonus = bool(bonus)

    def index(self, max_chunk_size: int = 2000) -> None:
        """Ingest data/raw/ and persist the index to data/processed/."""
        size = parse_positive_int(max_chunk_size, "max_chunk_size")
        if size is None:
            return
        if size > 2000 or size < 200:
            size = 2000
            print("invalide max_chunk_size, updated to 2000")

        chunks: list[ChunkData] = build_index(
            raw_dir=self.raw_dir,
            processed_dir=self.processed_dir,
            max_chunk_size=size,
            bonus=self.bonus,
        )
        print(
            f"Ingestion complete! Indexed {len(chunks)} chunks "
            f"under {self.raw_dir}"
        )

    def _retrieve_single(self, q_str: str, k: int) -> list[MinimalSource]:
        """Retrieve top-k sources for a single query (using cache in bonus)."""
        cache = load_cache(self.processed_dir) if self.bonus else {}
        cache_key = f"search:{k}:{q_str}"

        if self.bonus and cache_key in cache:
            print("[Cache hit]")
            return [MinimalSource(**s) for s in cache[cache_key]]

        retriever = get_retriever(self.processed_dir, k, self.bonus)
        if retriever is None:
            return []

        results = search_chunks(q_str, retriever, k=k)
        if self.bonus:
            cache[cache_key] = [r.model_dump() for r in results]
            save_cache(cache, self.processed_dir)
        return results

    def search(self, query: str = "", k: int = 2) -> None:
        """CLI command: return the top-k sources for a single query."""
        k_val = parse_positive_int(k, "k")
        q_str = str(query).strip()
        if not q_str or k_val is None:
            print("Empty query or k<=0: no results.")
            return

        results = self._retrieve_single(q_str, k_val)
        for r in results:
            print(
                f"{r.file_path} "
                f"[{r.first_character_index}:{r.last_character_index}]"
            )

    def search_dataset(
        self,
        dataset_path: str = "",
        k: int = 10,
        save_directory: str = "",
    ) -> None:
        """Run search over a dataset and save a StudentSearchResults JSON."""
        k_val = parse_positive_int(k, "k")
        if k_val is None:
            return

        if not str(dataset_path).strip() or not str(save_directory).strip():
            print("Both --dataset_path and --save_directory are required.")
            return

        src_path = Path(str(dataset_path))
        dataset = load_dataset(src_path)
        if dataset is None:
            return

        retriever = get_retriever(self.processed_dir, k_val, self.bonus)
        if retriever is None:
            return

        output = search_on_dataset(dataset, retriever, k_val)
        save_json_output(
            output.model_dump(),
            str(save_directory),
            src_path.name,
            "student_search_results",
        )

    def answer(self, query: str = "", k: int = 5) -> None:
        """Answer a single query using the retrieved context."""
        k_val = parse_positive_int(k, "k")
        q_str = str(query).strip()
        if not q_str or k_val is None:
            print("Empty query or k<=0: no answer generated.")
            return

        cache = load_cache(self.processed_dir) if self.bonus else {}
        cache_key = f"answer:{k_val}:{q_str}"
        if self.bonus and cache_key in cache:
            print("[Cache hit]")
            print(cache[cache_key])
            return

        sources = self._retrieve_single(q_str, k_val)
        if not sources:
            print("No sources retrieved.")
            return

        llm = load_llm()
        if llm is None:
            return
        tokenizer, model = llm

        response = generate_answer(q_str, sources, tokenizer, model)
        if self.bonus:
            cache = load_cache(self.processed_dir)
            cache[cache_key] = response
            save_cache(cache, self.processed_dir)

        print(response)

    def answer_dataset(
        self,
        student_search_results_path: str = "",
        save_directory: str = "",
    ) -> None:
        """Generate answers for a dataset of search results and save JSON."""
        if (
            not str(student_search_results_path).strip()
            or not str(save_directory).strip()
        ):
            print(
                "Both --student_search_results_path and "
                "--save_directory are required."
            )
            return

        src_path = Path(str(student_search_results_path))
        search_results = load_search_results(src_path)
        if search_results is None:
            return

        llm = load_llm()
        if llm is None:
            return
        tokenizer, model = llm

        output = answer_on_dataset(search_results, tokenizer, model)
        save_json_output(
            output.model_dump(),
            str(save_directory),
            src_path.name,
            "student_search_results_and_answer",
        )

    def evaluate(
        self,
        student_search_results_path: str = "",
        dataset_path: str = "",
    ) -> None:
        """Report recall@k of student search results against ground truth."""
        if (
            not str(student_search_results_path).strip()
            or not str(dataset_path).strip()
        ):
            print(
                "Both --student_search_results_path and "
                "--dataset_path are required."
            )
            return

        student_results = load_search_results(
            Path(str(student_search_results_path))
        )
        if student_results is None:
            return

        dataset = load_dataset(Path(str(dataset_path)))
        if dataset is None:
            return

        is_valid = validate_student_sources(student_results)
        print(f"Student data is valid: {is_valid}")
        if not is_valid:
            return

        scores = evaluate_search_results(student_results, dataset)
        if scores is None:
            return

        print("Evaluation Results")
        print("=" * 40)
        for k, score in scores.items():
            print(f"Recall@{k}: {score:.3f} ({score * 100:.1f}%)")

    def serve(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Start the local FastAPI HTTP server."""
        port_val = parse_positive_int(port, "port")
        if port_val is None:
            return
        import uvicorn
        from src.api import app

        uvicorn.run(app, host=str(host), port=port_val)


if __name__ == "__main__":
    fire.Fire(RagCLI)
