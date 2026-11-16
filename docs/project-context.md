# Project Context: RAG Against the Machine

Last reviewed: 2026-10-30

Sources: `en.subject.pdf` (Version 2.0, extracted with `pdftotext`; page
numbers below are the printed footer numbers), plus the current files in
`src/`, `Makefile`, `pyproject.toml`, `.gitignore`, and `data/`.

Facts marked **Verified** were checked against the PDF text or the code.
Anything not checked is marked **Unverified**.

---

## 1. Project Overview

- **Purpose**: A RAG system that answers questions about the vLLM codebase
  (`data/raw/vllm-0.10.1`). It indexes the code, retrieves relevant source
  locations, generates answers with `Qwen/Qwen3-0.6B`, and measures retrieval
  with recall@k. (p.10)
- **What is graded**: Whether it retrieves the right source locations and
  gives answers grounded in them. Retrieval quality, grounding, and prompt
  strategy count for more than perfect answer wording. (p.10, p.12)
- **Four RAG stages**: Indexing, Retrieving, Augmenting, Generating. (p.7)
- **Actors**: The developer, the provided `moulinette` executable (scores
  retrieval), and peer reviewers (may ask for a small recode). (p.17, p.24-25)

---

## 2. Glossary

| Term | Meaning | Source |
|---|---|---|
| MinimalSource | `file_path` + `first_character_index` + `last_character_index` | p.12, p.14 |
| recall@k | Share of a question's correct sources found in the top-k results. A source counts as found if it is in the same file and overlaps with IoU ≥ 0.05 | p.19 |
| max_context_length | Moulinette limit: any retrieved source longer than 2000 chars makes the **whole output invalid** | p.11, p.17 |
| DatasetScope | `UnansweredQuestions` or `AnsweredQuestions`, used to scope output folders | p.17 |
| moulinette | Provided grading binary (`moulinette-ubuntu` / `-fedora`, rename to `moulinette`). Your code must never import or call it | p.16-17 |

---

## 3. Source Document Index (`en.subject.pdf`)

| Section | Page | Key content |
|---|---|---|
| III AI Instructions | 4-6 | You must understand and be able to explain all AI-generated code |
| V.1 General Rules | 8 | Python ≥ 3.10, flake8, graceful exceptions, context managers, type hints, mypy passes, PEP 257 docstrings |
| V.2 Makefile | 8-9 | `install`, `run`, `debug`, `clean`, `lint` (exact flags), optional `lint-strict` |
| V.3 Guidelines | 9 | Tests (not graded), `.gitignore`, venv |
| V.4 Additional Req. | 9 | Pydantic for exchanged models, flake8 on bonus files too, **uv** (graders only run `uv sync`), **Python Fire** CLI, **tqdm**, `Qwen/Qwen3-0.6B` default |
| VI.1 Indexing | 10-11 | ≤ 5 min, two chunking strategies (Python, Markdown/text), TF-IDF or BM25, `--max_chunk_size` default 2000 and never above it |
| VI.2 Retrieval | 11 | Exact `file_path`, single and batch queries, recall@5 ≥ 80% docs / ≥ 50% code |
| VI.3 Answer generation | 12 | Context within the token budget, structured JSON, coherent, grounded, on point |
| VI.4 Data Models | 12-13 | The 7 pydantic models (you may extend them) |
| VI.5 Output | 14-15 | JSON formats for search results and answers |
| VI.6 CLI | 16 | 6 commands, configurable paths, edge cases must never crash |
| VI.7 Layout & pipeline | 16-18 | Required directory layout, `index → search_dataset → moulinette → answer_dataset` |
| VII Evaluation | 19-20 | IoU 0.05, ≤ 5 min indexing, ≤ 90 s per 200 questions |
| VIII README | 21-22 | Required first line + sections, in English |
| IX Bonus | 23 | 5 bonuses, graded only if the mandatory part fully passes |
| X Submission | 24-25 | No large data, weights, or outputs in the repo; recode step |

---

## 4. Technology Stack (Verified from `pyproject.toml`)

| Area | Technology | Notes |
|---|---|---|
| Runtime | Python `>=3.14` | Subject needs ≥ 3.10. 3.14 is allowed, but the evaluator's machine must have it |
| Packaging | uv (`uv.lock` present) | Required (p.9) |
| Models | pydantic ≥ 2.13.5 | Required (p.9) |
| CLI | fire ≥ 0.7.1 | Required (p.9) |
| Progress | tqdm ≥ 4.70.1 | Required (p.9) |
| Chunking | langchain-text-splitters ≥ 1.1.2 | |
| Retrieval | rank-bm25 ≥ 0.2.2, langchain-community ≥ 0.4.2 (`BM25Retriever`) | |
| LLM | transformers ≥ 5.17.0, torch ≥ 2.14.0 | Not used in `src/` yet |
| Dev | flake8, mypy, pytest | No tests exist yet |

---

## 5. Repository Map

| Path | Responsibility | Status |
|---|---|---|
| `src/__main__.py` | Fire CLI `RagCLI` with `index` and `search` | Verified |
| `src/models.py` | The 7 subject models + `ChunkData(MinimalSource)` with `content` | Verified |
| `src/indexing.py` | Finds `*.py` / `*.md` files, splits them, writes `data/processed/index.json` | Verified |
| `src/retriever.py` | Loads `index.json`, builds `BM25Retriever`, returns `MinimalSource`s | Verified |
| `main.py` | Old experiments, almost all commented out | Verified |
| `data/raw/vllm-0.10.1/` | Corpus | Present |
| `data/datasets_public/{Answered,Unanswered}Questions/` | `dataset_docs_public.json`, `dataset_code_public.json` | Present, but **the folder name differs from the subject** (see §10) |
| `data/processed/index.json` (~24 MB), `bm25.pkl` (~43 MB) | Chunks + pickled `BM25Retriever`, both written by `index` (gitignored) | `search` loads `bm25.pkl` and doesn't rebuild BM25 |
| `my-antigravity-skills/` | Agent skills repo, not part of the project | Note: `flake8 .` / `mypy .` will scan it (see §12) |

---

## 6. Current Data Flow (Verified from code)

```mermaid
flowchart LR
    A["data/raw/**/*.py, *.md"] --> B["indexing.build_index"]
    B --> C["data/processed/index.json"]
    B --> P["data/processed/bm25.pkl"]
    P --> E["retriever.load_retriever"]
    Q["search query"] --> E
    E --> F["print path [start:end]"]
```

- Python files use `RecursiveCharacterTextSplitter.from_language(PYTHON)` and
  Markdown files use `from_language(MARKDOWN)`. Overlap is 15%,
  `add_start_index=True`.
- Each chunk is checked with `file_text[start:end] == content`. Chunks longer
  than 2000 are skipped.
- `file_path = str(Path("data/raw") / ...)`, which gives
  `data/raw/vllm-0.10.1/...`. This matches the subject's verbatim-path rule.
- `index` builds BM25 once and pickles it (`save_retriever`). `search`
  unpickles it (`load_retriever`) and sets `k`. A missing or corrupt file
  prints a message instead of a traceback.

---

## 7. Data Models (Verified: `src/models.py` matches p.12-13)

`MinimalSource`, `UnansweredQuestion`, `AnsweredQuestion`, `RagDataset`,
`MinimalSearchResults`, `MinimalAnswer`, `StudentSearchResults`,
`StudentSearchResultsAndAnswer` are defined exactly as in the subject. The
extra `ChunkData` model adds `content`.

---

## 8. Required CLI (p.16) vs. Implementation

| Command | Required options | Implemented? |
|---|---|---|
| `index` | `--max_chunk_size <int>` | Yes. Values outside [200, 2000] are reset to 2000 (the 200 floor is our choice, not the subject's) |
| `search` | `<query> --k <int>` | Yes. Prints `path [start:end]`, default k=2 |
| `search_dataset` | `--dataset_path --k --save_directory` | **Yes**. Saves `StudentSearchResults` JSON to `<save_directory>/<dataset_filename>` |
| `answer` | `<query> --k` | **Yes**. Uses `Qwen/Qwen3-0.6B` with `enable_thinking=False` |
| `answer_dataset` | `--student_search_results_path --save_directory` | **Yes**. Saves `StudentSearchResultsAndAnswer` JSON to `<save_directory>/<filename>` |
| `evaluate` | `--student_search_results_path --dataset_path` | **Yes**. Validates max chunk length (≤ 2000) and reports `Recall@1, 3, 5, 10` (IoU ≥ 0.05) |

All paths must be CLI arguments and never hard-coded (p.16-17). Edge cases
(empty or nonsensical query, k=0, missing files, malformed JSON) must never
produce a traceback (p.16).

---

## 9. Business Rules (all from the PDF)

1. No retrieved source may be > 2000 chars, or the whole output is invalid. (p.11)
2. `file_path` is compared verbatim. (p.11, p.14)
3. Save outputs scoped by dataset to avoid overwrites. (p.17)
4. Indexing ≤ 5 min. Retrieval ≤ 90 s per 200 questions. (p.10, p.20)
5. Recall@5 ≥ 80% (docs), ≥ 50% (code). (p.11, p.19-20)
6. Answers must use `Qwen/Qwen3-0.6B`. Other models are fine only if it all still works with Qwen. (p.9)
7. Never import or call the moulinette. (p.16)
8. Don't commit large data, weights, or outputs. (p.24)

---

## 10. Requirements Traceability

| Requirement | Page | Code evidence | Status | Gap |
|---|---|---|---|---|
| Python ≥ 3.10, uv | 8-9 | `pyproject.toml`, `uv.lock` | Implemented | — |
| Makefile rules + exact lint flags | 8-9 | `Makefile` | Implemented | Flags match the subject |
| flake8 clean | 8 | `src/` | **Failing** | 33 issues in `src/` (blank lines, whitespace, line length) |
| mypy clean (`--disallow-untyped-defs`) | 8 | `src/indexing.py` | **Failing** | 5 `no-untyped-def` errors: `data_spliter`, `save_index`, `build_index`, `load_chunks`, `RagCLI.__init__` |
| PEP 257 docstrings | 8 | — | **Partial** | `models.py`, `indexing.py` have none. `build_retriever` uses a one-line `"..."` docstring |
| Pydantic models | 12-13 | `src/models.py` | Implemented | — |
| Two chunking strategies | 10 | `indexing.build_index` | Implemented | — |
| BM25 / TF-IDF | 10 | `retriever.build_retriever` | Implemented | Default tokenizer is whitespace `split()`, so identifiers attached to punctuation won't match (affects code recall) |
| `--max_chunk_size` ≤ 2000 | 11 | `__main__.index` | Implemented | — |
| tqdm progress | 9, 16 | `indexing.data_spliter`, `retriever.search_on_dataset`, `generator.answer_on_dataset` | **Implemented** | Present in `index`, `search_dataset`, and `answer_dataset` |
| Single query search | 11, 16 | `__main__.search` | Implemented | — |
| Batch search → JSON | 11, 16 | `__main__.search_dataset`, `retriever.search_on_dataset` | **Implemented** | Validated against `StudentSearchResults` on docs (100 q, 11.7 s) and code (99 q, 12.0 s) |
| Answer generation (Qwen) | 12, 16 | `src/generator.py`, `__main__.answer`, `__main__.answer_dataset` | **Implemented** | Both `answer` and `answer_dataset` implemented with `Qwen/Qwen3-0.6B` |
| `evaluate` (recall@k, IoU 0.05) | 16, 19 | `src/evaluator.py`, `__main__.evaluate` | **Implemented** | Reports Recall@1, 3, 5, 10 and validates ≤ 2000 char constraint |
| Data layout `data/datasets/...` | 17 | `data/datasets_public/` | **Conflicting** | Subject expects `data/datasets/{Unanswered,Answered}Questions/`. Paths are CLI args, so this matters mostly for docs and examples |
| Indexing ≤ 5 min | 10, 20 | `index` | Implemented | Measured 8.8 s, 14,713 chunks (2026-10-30) |
| ≤ 90 s / 200 questions | 20 | `search_dataset` | **Implemented** | Measured ~9 s total for 199 questions across docs (4 s) + code (5 s) datasets |
| Recall@5 targets | 11, 19 | `src/retriever.py`, `src/indexing.py` | **Implemented (Passes both)** | Moulinette verified: **87.0% Recall@5 on docs** (target ≥ 80%) and **85.9% Recall@5 on code** (target ≥ 50%) |
| README requirements | 21-22 | `README.md` (2 lines) | **Missing** | Needs the italic 42 first line, Description, Instructions, Resources (incl. AI use), Architecture, Chunking, Retrieval, Performance, Design decisions, Challenges, Example usage |
| Bonuses | 23 | — | Not started | Graded only after the mandatory part fully passes |

---

## 11. Setup and Commands

| Goal | Command | Verified? |
|---|---|---|
| Install | `make install` (`uv sync`) | **No**, not run in this review |
| Index | `uv run python -m src index --max_chunk_size 2000` | Yes (via `.venv/bin/python`), 8.8 s |
| Search | `uv run python -m src search "<query>" --k 5` | Yes (via `.venv/bin/python`) |
| Lint | `make lint` | Partially: `flake8 src` ran (33 issues); see §12 for mypy |
| Clean | `make clean` | No |

---

## 12. Known Issues, Risks, Open Questions

- **`make lint` scope**: `flake8 .` / `mypy .` have no exclude config, so they
  will also scan `.venv/`, `data/raw/vllm-0.10.1/` and `my-antigravity-skills/`.
  This is likely why lint runs were very slow. Consider a `.flake8` / mypy
  `exclude`, or moving `my-antigravity-skills/` out of the repo.
- **mypy on `src/`**: 5 errors, all missing annotations (takes ~2 min to run).
- **`bm25.pkl` uses pickle**: it's only safe to load because `index` writes it
  locally. Never load a `bm25.pkl` from somewhere else.
- **`main.py`**: dead experimental code at the root. Consider removing it.
- **Python 3.14 pin**: open question. Will the evaluator's machine have
  Python 3.14 available to uv?
- **No tests yet** (subject recommends pytest, p.9).
