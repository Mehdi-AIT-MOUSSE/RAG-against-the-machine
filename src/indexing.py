"""Corpus ingestion, language-aware chunking, and incremental indexing."""

import hashlib
from pathlib import Path
from langchain_chroma import Chroma
from langchain_classic.indexes import SQLRecordManager, index
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from tqdm import tqdm
from src.loader import EMBEDDING_MODEL, load_cache, load_retriever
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


def get_hash(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file's raw bytes."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def check_changed_files(
    code_files: list[Path],
    md_files: list[Path],
    processed_dir: Path,
) -> tuple[list[Path], list[Path], list[ChunkData], bool]:
    """Compare disk files against bm25.pkl and return changed files + kept."""
    old_retriever = (
        load_retriever(processed_dir)
        if (processed_dir / "bm25.pkl").exists()
        else None
    )
    old_chunks = (
        [ChunkData(**doc.metadata) for doc in old_retriever.docs]
        if old_retriever
        else []
    )
    old_hashes = {
        c.file_path: c.file_hash for c in old_chunks if c.file_hash
    }

    current_hashes = {str(p): get_hash(p) for p in code_files + md_files}
    changed_code = [
        p
        for p in code_files
        if current_hashes[str(p)] != old_hashes.get(str(p))
    ]
    changed_md = [
        p
        for p in md_files
        if current_hashes[str(p)] != old_hashes.get(str(p))
    ]
    unchanged_files = {
        path for path, h in current_hashes.items() if old_hashes.get(path) == h
    }
    kept_chunks = [c for c in old_chunks if c.file_path in unchanged_files]
    needs_rebuild = bool(
        changed_code
        or changed_md
        or len(unchanged_files) != len(old_hashes)
        or old_retriever is None
    )
    print(
        f"Incremental index: {len(changed_code) + len(changed_md)} "
        f"changed/new files, {len(unchanged_files)} unchanged files reused."
    )
    return changed_code, changed_md, kept_chunks, needs_rebuild


def data_spliter(
    data_files: list[Path], spliter: RecursiveCharacterTextSplitter
) -> list[ChunkData]:
    """Split files into validated ChunkData objects within 2000 chars."""
    data: list[ChunkData] = []

    for f in tqdm(data_files, desc="chunking Data..."):
        try:
            file_text = f.read_text(encoding="utf-8")
            f_hash = get_hash(f)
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
                    file_hash=f_hash,
                )
                data.append(chunk)

        except (OSError, UnicodeDecodeError) as err:
            print(f"Skipping {f}: {err}")
        except AssertionError:
            print(f"Skipping {f}: wrong indixing!")

    return data


def build_semantic_index(
    chunks: list[ChunkData], processed_dir: Path
) -> None:
    """Incrementally index chunks into ChromaDB using SQLRecordManager."""
    try:
        processed_dir.mkdir(parents=True, exist_ok=True)
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, show_progress=True)
        vector_store = Chroma(
            collection_name="vllm_chunks",
            embedding_function=embeddings,
            persist_directory=str(processed_dir / "chroma"),
        )
        db_url = f"sqlite:///{processed_dir / 'record_manager.sql'}"
        record_manager = SQLRecordManager(
            "chroma/vllm_chunks", db_url=db_url
        )
        record_manager.create_schema()

        docs = [
            Document(
                page_content=f"{c.file_path}\n{c.content}",
                metadata=c.model_dump(),
            )
            for c in chunks
        ]

        stats = index(
            docs,
            record_manager,
            vector_store,
            cleanup="full",
            source_id_key="file_path",
            batch_size=5461
        )
        print(f"ChromaDB incremental index: {stats}")
    except Exception as err:
        print(f"Failed to update ChromaDB index: {err}")


def build_index(
    raw_dir: Path,
    processed_dir: Path,
    max_chunk_size: int,
    bonus: bool = False,
) -> list[ChunkData]:
    """Chunk files in raw_dir and update BM25 (and Chroma when bonus=True)."""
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

    if bonus:
        changed_code, changed_md, kept_chunks, needs_rebuild = (
            check_changed_files(code_files, md_files, processed_dir)
        )
    else:
        changed_code, changed_md, kept_chunks, needs_rebuild = (
            code_files,
            md_files,
            [],
            True,
        )

    code_chunks = (
        data_spliter(changed_code, code_spliter) if changed_code else []
    )
    md_chunks = data_spliter(changed_md, md_spliter) if changed_md else []

    all_chunks = kept_chunks + code_chunks + md_chunks
    if not all_chunks:
        print("No chunks found to index.")
        return []

    if needs_rebuild:
        print("building BM25 retriever...")
        save_retriever(build_retriever(all_chunks), processed_dir)
        load_retriever.cache_clear()
        (processed_dir / "cache.json").unlink(missing_ok=True)
        load_cache.cache_clear()

    if bonus and (needs_rebuild or not (processed_dir / "chroma").exists()):
        print("updating ChromaDB semantic index...")
        build_semantic_index(all_chunks, processed_dir)

    return all_chunks
