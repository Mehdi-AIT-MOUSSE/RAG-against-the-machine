*This project has been created as part of the 42 curriculum by mehdi.*

# RAG Against the Machine

## Description

**RAG Against the Machine** is a Retrieval-Augmented Generation (RAG) system designed to answer technical questions about the **vLLM (`v0.10.1`)** codebase. It ingests and chunks Python source files and Markdown documentation into a searchable lexical index, retrieves the top-$k$ most relevant character spans for a given query, augments the prompt with grounded source snippets, and generates natural-language answers locally using `Qwen/Qwen3-0.6B`. Retrieval quality is evaluated using **Recall@$k$** at an Intersection-over-Union ($\text{IoU} \ge 0.05$) threshold.

---

## Instructions

### Prerequisites
- Python $\ge 3.10$
- [`uv`](https://docs.astral.sh/uv/) package manager

### Installation
```bash
make install
# or directly:
uv sync
```

### Makefile Targets
- `make install`: Install dependencies with `uv sync`.
- `make run ARGS="..."`: Run the CLI entrypoint (`uv run python -m src $(ARGS)`).
- `make debug`: Launch the CLI under `pdb`.
- `make clean`: Remove `__pycache__`, `.mypy_cache`, and `.pytest_cache`.
- `make lint`: Run `flake8 .` and `mypy .` with mandatory strict type-checking flags.
- `make lint-strict`: Run `flake8 .` and `mypy . --strict`.

---

## System Architecture

The system is organized into modular stages under `src/`:

```text
src/
├── __init__.py
├── __main__.py      # Python Fire CLI (RagCLI: index, search, search_dataset, answer, answer_dataset, evaluate, serve)
├── api.py           # FastAPI REST server (/health, /search, /answer)
├── models.py        # Pydantic data models exchanged across pipeline stages
├── indexing.py      # Corpus filtering, incremental SHA-256 hashing, chunking, BM25 & ChromaDB persistence
├── retriever.py     # Identifier-aware tokenizer, BM25Retriever, and single/batch search
├── loader.py        # Loaders and helpers for chunks.json, bm25.pkl, hybrid EnsembleRetriever, cache.json, and datasets
├── generator.py     # Qwen/Qwen3-0.6B loading, chunks.json context assembly, and grounded answer generation
└── evaluator.py     # Span validation (<= 2000 chars) and IoU >= 0.05 Recall@k calculation
```

1. **Indexing (`src/indexing.py`)**: Scans `data/raw/`, splits code and documentation into character-tracked chunks (`ChunkData` with SHA-256 `file_hash`), persists `data/processed/chunks.json` (keyed by `"file_path:start:end"`), builds `data/processed/bm25.pkl`, and (in bonus mode) updates `data/processed/chroma/` incrementally via `SQLRecordManager`.
2. **Retrieval (`src/retriever.py` & `src/loader.py`)**: Ranks chunks using `BM25Retriever` over identifier-aware tokens—or a hybrid `EnsembleRetriever` combining BM25 and Chroma semantic search when bonus mode is enabled—returning `MinimalSource` spans (`file_path`, `first_character_index`, `last_character_index`).
3. **Augmentation & Generation (`src/generator.py`)**: Looks up retrieved chunks in `data/processed/chunks.json` (`build_context`, falling back to raw file slicing if needed), formats a chat prompt with `/no_think`, and generates a grounded response with `Qwen/Qwen3-0.6B`.
4. **Evaluation (`src/evaluator.py`)**: Verifies that no retrieved span exceeds `2000` characters and computes `Recall@1`, `Recall@3`, `Recall@5`, and `Recall@10` against ground-truth `AnsweredQuestions`.
5. **REST API (`src/api.py`)**: Exposes `/health`, `/search`, and `/answer` endpoints powered by FastAPI and Uvicorn.

---

## Chunking Strategy

Python source code and Markdown documentation have different syntactic boundaries, so `src/indexing.py` implements **two distinct language-aware chunking strategies** via `RecursiveCharacterTextSplitter`:

1. **Python Code Chunking (`Language.PYTHON`)**: Splits `.py` files along class definitions, function definitions (`def`), methods, and logical code blocks.
2. **Markdown / Text Chunking (`Language.MARKDOWN`)**: Splits `.md` and `CMakeLists.txt` files along headings, fenced code blocks, and paragraphs.

Both splitters use:
- Configurable `--max_chunk_size` (default `2000` characters, enforced never to exceed `2000` characters so `moulinette` validation always passes).
- `15%` chunk overlap (`int(max_chunk_size * 0.15)`) to preserve context across chunk boundaries.
- `add_start_index=True` verified with `assert file_text[start_index:last_index] == content` so character offsets are exact.
- Non-library noise directories (`tests`, `benchmarks`, `examples`, `.buildkite`, `.github`, `tools`) are excluded so unit tests and benchmark scripts do not outrank core library implementations.

---

## Retrieval Method

Retrieval uses **BM25 (`BM25Retriever` backed by `rank_bm25`)** with two code-search enhancements in `src/retriever.py`:

1. **Identifier-Aware Tokenizer (`tokenize_text` & `split_camel`)**:
   - Replaces punctuation with spaces while keeping alphanumeric characters and `_`.
   - Preserves full identifiers (`HTTPServer2`, `fused_moe`) while also splitting `snake_case` on `_` and `CamelCase` transitions (`HTTPServer2` $\rightarrow$ `http`, `server`, `2`).
   - Deduplicates tokens per word and lowercases all terms so natural-language questions match code identifiers and vice versa.
2. **Path Boosting (`build_retriever`)**:
   - Prepends `chunk.file_path` twice to each chunk's indexed text before BM25 scoring, giving strong lexical weight when a query mentions a module, feature, or filename.

---

## Performance Analysis

Measured on the reference vLLM `v0.10.1` corpus and public evaluation datasets:

| Metric | Target | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| **Indexing Time** | $\le 5\text{ min}$ | **~8.8 s** (10,089 chunks) | Pass |
| **Retrieval Throughput** | $\le 90\text{ s}$ / 200 questions | **~9.5 s** / 199 questions | Pass |
| **Docs `Recall@5`** | $\ge 80.0\%$ | **87.0%** (`Recall@1`: 61.0%, `Recall@3`: 82.0%, `Recall@10`: 91.0%) | Pass |
| **Code `Recall@5`** | $\ge 50.0\%$ | **85.9%** (`Recall@1`: 56.6%, `Recall@3`: 80.8%, `Recall@10`: 88.9%) | Pass |

Effect of `--max_chunk_size` on `Recall@5`:
- `max_chunk_size = 2000`: **87.0%** on docs, **85.9%** on code (fewer fragmented functions/sections, best lexical context).
- Smaller chunk sizes (e.g., `1000`) increase chunk count and slightly lower recall when class/function signatures are separated from their bodies.

---

## Design Decisions

- **Persisting Pickled BM25 (`bm25.pkl`) Alongside `chunks.json`**: Re-tokenizing 10,089 chunks on every single-query CLI call would add several seconds of startup latency. Saving `bm25.pkl` during `index` makes `search` and `search_dataset` load in ~1 second, while `chunks.json` maps `"file_path:start:end"` directly to `ChunkData` for $O(1)$ context lookup and SHA-256 file change tracking.
- **Identifier Decomposition (`split_camel` + `snake_case`)**: Standard whitespace tokenizers fail on `vLLM` code queries where identifiers are attached to parentheses or written in `CamelCase`. Splitting compound identifiers boosted code `Recall@5` well above the 50% bar (to 85.9%).
- **Disabling Thinking Mode (`/no_think`) in `Qwen/Qwen3-0.6B`**: Qwen3 models emit `<think>...</think>` reasoning chains by default, which consumes token budget and slows CPU inference. Appending `/no_think` and stripping `</think>` produces direct, concise answers grounded in the retrieved context.

---

## Bonus Features

When `--bonus=True` (default in `RagCLI`), the pipeline enables five bonus extensions:

1. **Incremental Indexing**: Computes a SHA-256 `file_hash` for each file and compares against `data/processed/chunks.json` (`check_changed_files`) so unchanged repositories skip re-indexing, while `SQLRecordManager` (`record_manager.sql`) incrementally updates only modified/new/deleted chunks in ChromaDB.
2. **Semantic Embeddings (`ChromaDB`)**: Encodes chunks with `sentence-transformers/all-MiniLM-L6-v2` into a persistent local vector store (`data/processed/chroma/`).
3. **Hybrid Retrieval (`EnsembleRetriever`)**: Combines lexical `BM25Retriever` ($0.5$) and dense `Chroma` vector search ($0.5$) via Reciprocal Rank Fusion (RRF).
4. **Query & Answer Caching**: Caches single-query `search` and `answer` outputs on disk in `data/processed/cache.json` to avoid redundant retrieval and LLM inference.
5. **FastAPI REST Server (`serve`)**: Launches a web API (`src/api.py`) with `/health`, `/search`, and `/answer` endpoints.

---

## Challenges Faced

1. **Code Identifier Mismatch in Lexical Search**: Default BM25 whitespace tokenization missed functions like `def foo(bar):` because `foo(bar):` was treated as one token. Writing `tokenize_text` and `split_camel` solved punctuation stripping and sub-token matching.
2. **Test Files Outranking Library Code**: The raw vLLM repository contains hundreds of unit test files under `tests/` that repeat class and function names. Filtering out `EXCLUDED_DIRS` during indexing significantly improved precision on both code and documentation datasets.
3. **Exact Character Offset Alignment**: Ensuring every chunk's `[first_character_index:last_character_index]` slice matches the raw file verbatim and stays $\le 2000$ characters required validating slices at index time and storing exact spans in `chunks.json`.

---

## Example Usage

### 1. Index the Corpus
```bash
uv run python -m src index --max_chunk_size 2000
# or via Makefile:
make run ARGS="index --max_chunk_size 2000"
```

### 2. Search a Single Query
```bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
```

### 3. Search a Full Dataset
```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### 4. Evaluate Retrieval Recall@k
```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

### 5. Answer a Single Question
```bash
uv run python -m src answer "How to configure the OpenAI server?" --k 5
```

### 6. Generate Answers for a Dataset
```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### 7. Start the FastAPI Server (Bonus)
```bash
uv run python -m src serve --host 127.0.0.1 --port 8000
```

---

## Resources

### References
- Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.
- Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
- [LangChain Text Splitters Documentation](https://python.langchain.com/docs/concepts/text_splitters/)
- [Hugging Face Transformers — Qwen3 Documentation](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/)
- [Python Fire CLI Guide](https://google.github.io/python-fire/guide/)

### AI Usage
AI tools were used as an assistant during development for:
- Reviewing subject requirements and verifying Pydantic schema compatibility.
- Designing unit tests (`tests/test_rag.py`) covering IoU math, chunking, retrieval, and CLI edge cases.
- Formatting and linting cleanup to adhere to `flake8`, `mypy`, and PEP 257 docstring standards.
All core logic (chunking, BM25 tokenization, retrieval pipeline, answer generation, and evaluation) was reviewed, tested, and verified against the reference `moulinette`.
