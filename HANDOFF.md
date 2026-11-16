# Project Handoff — RAG Against the Machine

## 1. What We Have Done So Far

All **6 mandatory CLI commands**, data models, retrieval tuning, and local LLM answer generation are implemented and tested:

| Component / Command | Status | Summary / Measured Performance |
|---|---|---|
| **Pydantic Models** (`src/models.py`) | Done | All 7 required models + `ChunkData` |
| **`index`** | Done | Chunks Python + Markdown + `CMakeLists.txt` (10,089 chunks in **~8.8 s**, limit ≤ 5 min) and persists `index.json` + `bm25.pkl` |
| **`search`** | Done | Loads pickled `bm25.pkl` and prints top-$k$ `file_path [start:end]` |
| **`search_dataset`** | Done | Searches 100 docs + 99 code questions in **~9.5 s total** (limit ≤ 90 s for 200 questions) and writes `StudentSearchResults` JSON |
| **`answer`** | Done | Retrieves top-$k$ snippets and generates grounded answers using `Qwen/Qwen3-0.6B` |
| **`answer_dataset`** | Done | Batch-generates answers from a `StudentSearchResults` JSON and writes `StudentSearchResultsAndAnswer` JSON |
| **`evaluate`** | Done | Computes `Recall@1, 3, 5, 10` (IoU ≥ 0.05) and checks `max_context_length <= 2000`; matches `moulinette-ubuntu` 100% |
| **Moulinette Docs `Recall@5`** | **PASS** | **87.0%** (required ≥ 80.0%) |
| **Moulinette Code `Recall@5`** | **PASS** | **85.9%** (required ≥ 50.0%) |

---

## 2. How Each Part of the Project Works

```text
src/
├── __init__.py
├── __main__.py      # Python Fire CLI entrypoint (RagCLI)
├── models.py        # Pydantic schemas exchanged between stages
├── indexing.py      # Corpus filtering, language-aware chunking, index persistence
├── retriever.py     # Code-aware BM25 tokenizer, retriever builder, single & batch search
├── loader.py        # Safe loaders for bm25.pkl, RagDataset JSON, and StudentSearchResults JSON
├── generator.py     # Qwen/Qwen3-0.6B loader, context builder, single & batch answer generation
└── evaluator.py     # IoU >= 0.05 Recall@k calculator and chunk-length validator
```

### `src/models.py` — Data Contracts
Defines the Pydantic models required by the subject:
- `MinimalSource`: `file_path`, `first_character_index`, `last_character_index`.
- `UnansweredQuestion` & `AnsweredQuestion`: input dataset question schemas.
- `RagDataset`: list of `AnsweredQuestion | UnansweredQuestion`.
- `MinimalSearchResults` & `StudentSearchResults`: output schema of `search_dataset`.
- `MinimalAnswer` & `StudentSearchResultsAndAnswer`: output schema of `answer_dataset`.
- `ChunkData(MinimalSource)`: internal model that adds `content: str` for `index.json`.

### `src/indexing.py` — Ingestion & Chunking
- **Corpus filtering (`EXCLUDED_DIRS`)**: Skips noisy non-library folders (`tests`, `benchmarks`, `examples`, `.buildkite`, `.github`, `tools`) so unit tests do not outrank real `vllm/` source files, and includes `CMakeLists.txt` alongside `*.md`.
- **Two chunking strategies**:
  - `Language.PYTHON` splitter for `.py` files.
  - `Language.MARKDOWN` splitter for `.md` and `CMakeLists.txt` files.
  - Both use `add_start_index=True` and `chunk_overlap = 15%`, verify `file_text[start:end] == content`, and skip any chunk `> 2000` chars.
- **Persistence**: Saves raw chunks to `data/processed/index.json` and the built `BM25Retriever` to `data/processed/bm25.pkl`.

### `src/retriever.py` — Lexical Search (BM25)
- **`tokenize_text(text)`**: Custom `preprocess_func` for `BM25Retriever` that:
  1. Splits on punctuation (`[A-Za-z0-9_]+`).
  2. Splits `snake_case` (on `_`) and `CamelCase` (`FusedMoE` → `fused`, `moe`) while keeping full identifiers.
  3. Lowercases everything and removes common English stopwords (`the`, `is`, `what`, `how`, `vllm`, etc.).
- **`build_retriever(chunks)`**: Prepends `chunk.file_path` to `Document.page_content` so file/module names in questions match directly while keeping the original character offsets in `metadata`.
- **`search_chunks` & `search_on_dataset`**: Queries `BM25Retriever` and returns `MinimalSource` / `StudentSearchResults`.

### `src/loader.py` — Safe File Loading
- **`load_retriever`**: Loads `data/processed/bm25.pkl` and catches missing/corrupt pickle files without crashing.
- **`load_dataset`**: Reads and validates a `RagDataset` JSON file.
- **`load_search_results`**: Reads and validates a `StudentSearchResults` JSON file.

### `src/generator.py` — Local LLM Answer Generation (`Qwen/Qwen3-0.6B`)
- **`load_llm`**: Loads `AutoTokenizer` and `AutoModelForCausalLM` (`Qwen/Qwen3-0.6B`), using `torch.float32` on CPU (avoids slow software-emulated `bfloat16` on x86 CPUs) and falling back to `local_files_only=True` when offline.
- **`build_context`**: Reads `[first_character_index:last_character_index]` from disk for the top retrieved sources up to `max_chars=4000` so the question at the end of the prompt is never cut off by tokenizer truncation.
- **`generate_answer` & `answer_on_dataset`**: Formats chat messages with `enable_thinking=False` (skips `<think>...</think>` blocks for fast CPU inference) and runs greedy decoding (`do_sample=False`).

### `src/evaluator.py` — Local Recall@k Evaluator
- **`validate_student_sources`**: Verifies every retrieved span is `0 <= span <= 2000`.
- **`compute_iou` & `evaluate_search_results`**: Computes character-range Intersection over Union (`IoU >= 0.05`) on matching `file_path`s and reports `Recall@1`, `Recall@3`, `Recall@5`, and `Recall@10`.

---

## 3. Remaining Mandatory Cleanup Before Submission

1. **Pass `make lint` (`flake8` + `mypy`)**:
   - Fix the remaining PEP 8 formatting issues in `src/models.py`, `src/indexing.py`, `src/retriever.py`, and `src/__main__.py`.
   - Add missing type annotations on `data_spliter`, `save_index`, `build_index`, `load_chunks`, and `RagCLI.__init__` so `mypy` passes with zero errors.
   - Add `--exclude .venv,data,my-antigravity-skills` (or a `.flake8` / `pyproject.toml` `[tool.mypy]` config) so `make lint` only checks project code.
2. **Write the full `README.md`** (Subject Chapter VIII, pp. 21–22):
   - Italicized first line: `*This project has been created as part of the 42 curriculum by <login>.*`
   - Required sections: Description, Instructions, Resources (including AI usage), System architecture, Chunking strategy, Retrieval method, Performance analysis, Design decisions, Challenges faced, Example usage.
3. **Remove untracked/temporary files before pushing**:
   - Do not commit `moulinette-ubuntu`, `en.subject.pdf`, `my-antigravity-skills/`, or `data/`.

---

## 4. How to Add the 5 Bonus Parts (Recommended & Easiest Way)

> **Note:** Bonuses are only graded once the mandatory part passes 100% (including `make lint` and edge cases), and all bonus files must also pass `flake8` and `mypy`.

---

### Bonus 1: Semantic Embeddings (1 pt)
**What it does:** Builds a dense vector index on CPU alongside your BM25 lexical index so you can search by meaning even when exact words differ.

- **Recommended Tech:** `sentence-transformers` (`all-MiniLM-L6-v2`) + `numpy` (no FAISS or ChromaDB needed).
- **Why this is easiest:**
  - `all-MiniLM-L6-v2` is only ~80 MB, runs fast on CPU, and outputs 384-dim normalized vectors.
  - If vectors are L2-normalized (`normalize_embeddings=True`), cosine similarity across all 10,089 chunks is a **single 1-line NumPy matrix multiplication**: `scores = embeddings @ query_vec` (takes `< 5 ms`!).
- **How to implement (~25 lines):**
  1. `uv add sentence-transformers numpy`
  2. During `index`: encode `[f"{c.file_path}\n{c.content}" for c in chunks]` with `SentenceTransformer("all-MiniLM-L6-v2").encode(..., normalize_embeddings=True, show_progress_bar=True)` and save with `np.save("data/processed/embeddings.npy", matrix)`.
  3. During `search --mode semantic`: load `embeddings.npy` and `index.json`, encode the query, and take `np.argsort(embeddings @ query_vec)[::-1][:k]`.

---

### Bonus 2: Hybrid Retrieval (1 pt)
**What it does:** Combines BM25 rankings and semantic embedding rankings into a single merged result list.

- **Recommended Tech:** **Reciprocal Rank Fusion (RRF)** in pure Python (zero extra dependencies).
- **Why this is easiest:**
  - Raw BM25 scores (`0..40+`) and cosine similarity scores (`-1..1`) are on different scales. RRF only uses **rank positions**, so you never have to tune score normalization weights.
- **How to implement (~15 lines):**
  ```python
  def hybrid_rrf(
      bm25_sources: list[MinimalSource],
      sem_sources: list[MinimalSource],
      k: int,
      rrf_k: int = 60,
  ) -> list[MinimalSource]:
      scores: dict[tuple[str, int, int], float] = {}
      by_key: dict[tuple[str, int, int], MinimalSource] = {}
      for rank, src in enumerate(bm25_sources):
          key = (src.file_path, src.first_character_index, src.last_character_index)
          scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
          by_key[key] = src
      for rank, src in enumerate(sem_sources):
          key = (src.file_path, src.first_character_index, src.last_character_index)
          scores[key] = scores.get(key, 0.0) + 0.5 / (rrf_k + rank + 1)
          by_key[key] = src
      ranked_keys = sorted(scores, key=lambda x: scores[x], reverse=True)[:k]
      return [by_key[key] for key in ranked_keys]
  ```

---

### Bonus 3: Incremental Indexing (1 pt)
**What it does:** When a file in `data/raw/` changes, is added, or is deleted, re-chunks **only that file** instead of re-chunking all 1,034 files.

- **Recommended Tech:** Standard library `hashlib.sha256` (or file `stat().st_mtime_ns`) saved in `data/processed/file_hashes.json`.
- **Why this is easiest:** Uses only Python's standard library (`hashlib`, `json`).
- **How to implement (~30 lines in `src/indexing.py`):**
  1. Load previous `data/processed/file_hashes.json` (`{file_path: sha256}`) and previous `data/processed/index.json`.
  2. Scan current corpus files and compute each file's SHA-256 hash.
  3. Groupchunks from `index.json` by `file_path`:
     - **Unchanged files** (same SHA-256 and same `max_chunk_size`): reuse their existing chunks from `index.json` without re-splitting.
     - **Changed or new files**: run `data_spliter` only on those files.
     - **Deleted files**: drop their chunks automatically.
  4. Save updated `index.json`, `file_hashes.json`, and `bm25.pkl`, and print how many files were reused vs. re-indexed.

---

### Bonus 4: Caching (1 pt)
**What it does:** Caches the loaded index and repeated query results so repeated searches/answers return almost instantly.

- **Recommended Tech:** Standard library `json` / `hashlib` on disk (`data/processed/query_cache.json`) + `functools.lru_cache` in memory.
- **Why this is easiest:** Zero dependencies, ~20 lines of code, and easy to demonstrate live during evaluation (run the same `search` or `answer` command twice and show `0.05 s` on the second run).
- **How to implement:**
  1. Before running BM25 or LLM generation, check `data/processed/query_cache.json` for key `f"{command}:{max_chunk_size}:{k}:{query.strip()}"`.
  2. On cache hit, return the cached sources/answer immediately.
  3. On cache miss, compute the result and write it into `query_cache.json` (and clear `query_cache.json` whenever `index` runs).

---

### Bonus 5: Local HTTP API (1 pt)
**What it does:** Exposes HTTP endpoints (`/search`, `/answer`, `/health`) so the RAG pipeline can be queried over HTTP (e.g. with `curl`) with the retriever and LLM kept warm in memory.

- **Recommended Tech:** **FastAPI + Uvicorn** (`uv add fastapi uvicorn`) — or Python's built-in `http.server` if you want zero extra packages.
- **Why FastAPI is easiest:**
  - Already works natively with your Pydantic models (`MinimalSource`, `MinimalAnswer`).
  - Loads `bm25.pkl` and `Qwen/Qwen3-0.6B` **once** at server startup, so every `/search` request takes **~5 ms** instead of 3.5 s of CLI startup!
  - Automatically provides an interactive web UI at `http://127.0.0.1:8000/docs` that is very easy to demo during peer evaluation.
- **How to implement (~35 lines in `src/api.py` + `serve` command in `RagCLI`):**
  - `GET /health` → `{"status": "ok"}`
  - `GET /search?query=...&k=5` → returns `list[MinimalSource]`
  - `GET /answer?query=...&k=5` → returns `MinimalAnswer`
  - Add `def serve(self, host: str = "127.0.0.1", port: int = 8000) -> None:` to `RagCLI` in `src/__main__.py` so you can start it with `uv run python -m src serve --port 8000`.

