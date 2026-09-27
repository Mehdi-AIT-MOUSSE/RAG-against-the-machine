from src.models import ChunkData
from src.indexing import build_index
from src.retriever import load_chunks, build_retriever, search_chunks
from pathlib import Path
import fire

class RagCLI:
    """Command-line interface for the RAG pipeline."""
    def __init__(self):
        self.raw_dir = Path("data/raw")
        self.processed_dir = Path("data/processed")

    def index(self, max_chunk_size: int = 2000) -> None:
        """Ingest data/raw/ and persist the index to data/processed/."""
        if max_chunk_size > 2000 or max_chunk_size < 200:
            max_chunk_size = 2000
            print("invalide max_chunk_size, updated to 2000")

        chunks:list[ChunkData] = build_index(
                raw_dir=self.raw_dir,
                processed_dir=self.processed_dir,
                max_chunk_size=max_chunk_size
            )
        print(f"Ingestion complete! Indexed {len(chunks)} chunks under {str(self.raw_dir)}")

  
    def search(self, query: str, k: int = 2) -> None:
        """CLI command: return the top-k sources for a single query."""
        try:
            k = int(k)
        except ValueError:
            print("k must be a valide integer")
            return
            
        if not query.strip() or k <= 0:
            print("Empty query or k<=0: no results.")
            return

        chunks = load_chunks(self.processed_dir)
        if not chunks:
            print("No index found or index is empty.")
            return

        retriever = build_retriever(chunks, k)
        results = search_chunks(query, retriever)

        for r in results:
            print(f"{r.file_path} [{r.first_character_index}:{r.last_character_index}]")

if __name__ == "__main__":
    fire.Fire(RagCLI)
