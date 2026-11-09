"""Corpus ingestion, language-aware chunking, and index persistence."""

import json
from pathlib import Path
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from tqdm import tqdm
from src.models import ChunkData
from src.retriever import build_retriever, save_retriever

EXCLUDED_DIRS = {
    "tests",
    "benchmarks",
    "examples",
    ".buildkite",
    ".github",
    "tools",
}


def data_spliter(
    data_files: list[Path], spliter: RecursiveCharacterTextSplitter
) -> list[ChunkData]:
    """Split files into validated ChunkData objects within 2000 chars."""
    data: list[ChunkData] = []

    for f in tqdm(data_files, desc="chunking Data..."):
        try:
            file_text = f.read_text(encoding="utf-8")
            documents = spliter.create_documents([file_text])

            for document in documents:
                content = document.page_content
                start_index = int(document.metadata["start_index"])
                last_index = start_index + len(content)
                if last_index - start_index > 2000:
                    print(
                        f"Warning: chunk in {f} exceeds 2000 chars, skipping"
                    )
                    continue
                assert file_text[start_index:last_index] == content
                chunk = ChunkData(
                    file_path=str(f),
                    content=content,
                    first_character_index=start_index,
                    last_character_index=last_index,
                )
                data.append(chunk)

        except (OSError, UnicodeDecodeError) as err:
            print(f"Skipping {f}: {err}")
        except AssertionError:
            print(f"Skipping {f}: wrong indixing!")

    return data


def save_index(chunks: list[ChunkData], processed_dir: Path) -> None:
    """Persist the list of chunks as JSON under processed_dir/index.json."""
    try:
        processed_dir.mkdir(parents=True, exist_ok=True)
        data = [c.model_dump() for c in chunks]
        with open(processed_dir / "index.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError as err:
        print(f"Failed to save index: {err}")


def build_index(
    raw_dir: Path, processed_dir: Path, max_chunk_size: int
) -> list[ChunkData]:
    """Chunk Python and Markdown files in raw_dir and save the BM25 index."""
    if not raw_dir.exists():
        print(f"Raw directory not found at {raw_dir}.")
        return []

    code_files = [
        p
        for p in raw_dir.rglob("*.py")
        if not any(part in EXCLUDED_DIRS for part in p.parts)
    ]
    md_files = [
        p
        for p in list(raw_dir.rglob("*.md"))
        + list(raw_dir.rglob("CMakeLists.txt"))
        if not any(part in EXCLUDED_DIRS for part in p.parts)
    ]

    code_spliter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=max_chunk_size,
        chunk_overlap=int(max_chunk_size * 0.15),
        add_start_index=True,
    )
    md_spliter = RecursiveCharacterTextSplitter.from_language(
        language=Language.MARKDOWN,
        chunk_size=max_chunk_size,
        chunk_overlap=int(max_chunk_size * 0.15),
        add_start_index=True,
    )

    print("chunking Python code files:")
    code_chunks = data_spliter(code_files, code_spliter)

    print("chunking Markdown files:")
    md_chunks = data_spliter(md_files, md_spliter)

    all_chunks = code_chunks + md_chunks
    if not all_chunks:
        print("No chunks found to index.")
        return []

    save_index(all_chunks, processed_dir)
    print("building BM25 retriever...")
    save_retriever(build_retriever(all_chunks), processed_dir)

    return all_chunks
