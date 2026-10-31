from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from src.models import ChunkData
from src.retriever import build_retriever, save_retriever
from pathlib import Path
from tqdm import tqdm
import json


def data_spliter(data_files, spliter):
    data = []

    for f in tqdm(data_files, desc="chunking Data..."):
        try:
            file_text = f.read_text()
            documents = spliter.create_documents([file_text])

            for document in documents:
                content = document.page_content
                start_index = document.metadata["start_index"]
                last_index = start_index + len(content)
                if last_index - start_index > 2000:
                    print(f"Warning: chunk in {f} exceeds 2000 chars, skipping")
                    continue
                assert(file_text[start_index:last_index] == content)
                chunk = ChunkData(
                    file_path=str(f),
                    content=content,
                    first_character_index=start_index,
                    last_character_index=last_index
                )

                data.append(chunk)

        except (OSError, UnicodeDecodeError) as err:
            print(f"Skipping {f}: {err}")
        except AssertionError:
            print(f"Skipping {f}: wrong indixing!")

    return data

def save_index(chunks, processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    data = [c.model_dump() for c in chunks]
    with open(processed_dir / "index.json", "w") as f:
        json.dump(data, f, indent=2)

EXCLUDED_DIRS = {
    "tests",
    "benchmarks",
    "examples",
    ".buildkite",
    ".github",
    "tools",
}


def build_index(raw_dir, processed_dir, max_chunk_size):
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
        add_start_index=True
    )
    md_spliter = RecursiveCharacterTextSplitter.from_language(
        language=Language.MARKDOWN,
        chunk_size=max_chunk_size,
        chunk_overlap=int(max_chunk_size * 0.15),
        add_start_index=True
    )

    print("chunking Python code files:")
    code_chunks = data_spliter(code_files, code_spliter)    

    print("chunking Markdown files:")
    md_chunks = data_spliter(md_files, md_spliter)

    all_chunks = code_chunks + md_chunks

    save_index(all_chunks, processed_dir)
    print("building BM25 retriever...")
    save_retriever(build_retriever(all_chunks), processed_dir)

    return all_chunks

