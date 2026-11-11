"""Command-line interface for the RAG pipeline built with Python Fire."""

import json
from pathlib import Path
import fire
from src.evaluator import evaluate_search_results, validate_student_sources
from src.generator import answer_on_dataset, generate_answer, load_llm
from src.indexing import build_index
from src.loader import (
    load_cache,
    load_dataset,
    load_hybrid_retriever,
    load_retriever,
    load_search_results,
    save_cache,
)
from src.models import ChunkData, MinimalSource
from src.retriever import search_chunks, search_on_dataset


class RagCLI:
    """Command-line interface for the RAG pipeline."""

    def __init__(self, bonus: bool = False) -> None:
        """Initialize default paths and bonus mode toggle."""
        self.raw_dir = Path("data/raw")
        self.processed_dir = Path("data/processed")
        self.bonus = bool(bonus)

    def index(self, max_chunk_size: int = 2000) -> None:
        """Ingest data/raw/ and persist the index to data/processed/."""
        try:
            max_chunk_size = int(max_chunk_size)
        except (ValueError, TypeError):
            print("max_chunk_size must be a valid integer")
            return

        if max_chunk_size > 2000 or max_chunk_size < 200:
            max_chunk_size = 2000
            print("invalide max_chunk_size, updated to 2000")

        chunks: list[ChunkData] = build_index(
            raw_dir=self.raw_dir,
            processed_dir=self.processed_dir,
            max_chunk_size=max_chunk_size,
            bonus=self.bonus,
        )

        print(
            f"Ingestion complete! Indexed {len(chunks)} chunks "
            f"under {self.raw_dir}"
        )

    def search(self, query: str = "", k: int = 2) -> None:
        """CLI command: return the top-k sources for a single query."""
        try:
            k = int(k)
        except (ValueError, TypeError):
            print("k must be a valide integer")
            return

        q_str = str(query).strip()
        if not q_str or k <= 0:
            print("Empty query or k<=0: no results.")
            return

        cache_key = f"search:{k}:{q_str}"
        if self.bonus:
            cache = load_cache(self.processed_dir)
            if cache_key in cache:
                print("[Cache hit]")
                results = [MinimalSource(**s) for s in cache[cache_key]]
                for r in results:
                    print(
                        f"{r.file_path} "
                        f"[{r.first_character_index}:{r.last_character_index}]"
                    )
                return

        retriever = (
            load_hybrid_retriever(self.processed_dir, k)
            if self.bonus
            else load_retriever(self.processed_dir)
        )
        if retriever is None:
            return
        if not self.bonus:
            retriever.k = k  # type: ignore[union-attr]
        results = search_chunks(q_str, retriever, k=k)

        if self.bonus:
            cache = dict(load_cache(self.processed_dir))
            cache[cache_key] = [r.model_dump() for r in results]
            save_cache(cache, self.processed_dir)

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
        try:
            k = int(k)
        except (ValueError, TypeError):
            print("k must be a valid integer")
            return

        if k <= 0:
            print("k must be > 0: no results.")
            return

        if not str(dataset_path).strip() or not str(save_directory).strip():
            print("Both --dataset_path and --save_directory are required.")
            return

        src_path = Path(str(dataset_path))
        dataset = load_dataset(src_path)
        if dataset is None:
            return

        retriever = (
            load_hybrid_retriever(self.processed_dir, k)
            if self.bonus
            else load_retriever(self.processed_dir)
        )
        if retriever is None:
            return

        output = search_on_dataset(dataset, retriever, k)
        out_dir = Path(str(save_directory))
        out_path = out_dir / src_path.name
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(output.model_dump(), f, indent=2)
        except OSError as err:
            print(f"Failed to save search results to {out_path}: {err}")
            return

        print(f"Saved student_search_results to {out_path}")

    def answer(self, query: str = "", k: int = 5) -> None:
        """Answer a single query using the retrieved context."""
        try:
            k = int(k)
        except (ValueError, TypeError):
            print("k must be a valid integer")
            return

        q_str = str(query).strip()
        if not q_str or k <= 0:
            print("Empty query or k<=0: no answer generated.")
            return

        cache_key = f"answer:{k}:{q_str}"
        if self.bonus:
            cache = load_cache(self.processed_dir)
            if cache_key in cache:
                print("[Cache hit]")
                print(cache[cache_key])
                return

        retriever = (
            load_hybrid_retriever(self.processed_dir, k)
            if self.bonus
            else load_retriever(self.processed_dir)
        )
        if retriever is None:
            return
        if not self.bonus:
            retriever.k = k  # type: ignore[union-attr]
        sources = search_chunks(q_str, retriever, k=k)

        if not sources:
            print("No sources retrieved.")
            return

        llm = load_llm()
        if llm is None:
            return
        tokenizer, model = llm

        response = generate_answer(q_str, sources, tokenizer, model)
        if self.bonus:
            cache = dict(load_cache(self.processed_dir))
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
        out_dir = Path(str(save_directory))
        out_path = out_dir / src_path.name
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(output.model_dump(), f, indent=2)
        except OSError as err:
            print(f"Failed to save answers to {out_path}: {err}")
            return

        print(f"Saved student_search_results_and_answer to {out_path}")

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
        try:
            port = int(port)
        except (ValueError, TypeError):
            print("port must be a valid integer")
            return
        import uvicorn
        from src.api import app

        uvicorn.run(app, host=str(host), port=port)


if __name__ == "__main__":
    fire.Fire(RagCLI)
