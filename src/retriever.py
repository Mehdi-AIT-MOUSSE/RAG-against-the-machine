from src.models import ChunkData, MinimalSource
from pydantic import ValidationError
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
import json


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


def build_retriever(chunks: list[ChunkData], k: int) -> BM25Retriever:
    "convert chunks to langchane document and git the retriever"
    docs = [Document(page_content=chunk.content,
                     metadata=chunk.model_dump())
            for chunk in chunks]

    retriever = BM25Retriever.from_documents(docs)
    retriever.k = k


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