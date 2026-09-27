from src.models import ChunkData
from src.indixing import build_index
from pathlib import Path
import fire

class RagCLI:
    """Command-line interface for the RAG pipeline."""
    def index(self, max_chunk_size: int = 2000) -> None:
        """Ingest data/raw/ and persist the index to data/processed/."""
        if max_chunk_size > 2000 or max_chunk_size < 200:
            max_chunk_size = 2000
            print("invalide max_chunk_size, updated to 2000")

        chunks:list[ChunkData] = build_index(raw_dir=Path("data/raw"),
                    processed_dir=Path("data/processed"),
                    max_chunk_size=max_chunk_size)
        print(f"Ingestion complete! Indexed {len(chunks)} chunks under data/processed/")

if __name__ == "__main__":
    fire.Fire(RagCLI)
