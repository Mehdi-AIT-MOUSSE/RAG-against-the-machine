"""Unit tests for the RAG pipeline modules and CLI edge cases."""

import json
from pathlib import Path
from typing import Any
from src.__main__ import RagCLI
from src.evaluator import (
    compute_iou,
    evaluate_search_results,
    validate_student_sources,
)
from src.generator import answer_on_dataset, build_context, generate_answer
from src.indexing import build_index
from src.loader import load_dataset, load_retriever, load_search_results
from src.models import (
    AnsweredQuestion,
    ChunkData,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)
from src.retriever import (
    build_retriever,
    search_chunks,
    search_on_dataset,
    split_camel,
    tokenize_text,
)


class DummyBatch(dict[str, Any]):
    """Minimal dict-like tokenizer output with input_ids attribute."""

    def __init__(self, ids: list[int]) -> None:
        """Initialize batch with a single sequence of token IDs."""
        super().__init__(input_ids=[ids])
        self.input_ids = [ids]


class DummyTokenizer:
    """Offline mock tokenizer matching Hugging Face AutoTokenizer interface."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        """Format chat messages into a single string."""
        return "\n".join(m["content"] for m in messages)

    def __call__(self, text: str, return_tensors: str = "pt") -> DummyBatch:
        """Return dummy input_ids of length 3."""
        return DummyBatch([1, 2, 3])

    def decode(
        self, token_ids: list[int], skip_special_tokens: bool = True
    ) -> str:
        """Return a canned model output containing a think block."""
        return "<think>\n\n</think>\n\nMocked grounded answer."


class DummyTensor:
    """Minimal 1D tensor-like sliceable object with tolist()."""

    def __init__(self, data: list[int]) -> None:
        """Store integer token IDs."""
        self.data = data

    def __getitem__(self, idx: slice) -> "DummyTensor":
        """Slice token IDs."""
        return DummyTensor(self.data[idx])

    def tolist(self) -> list[int]:
        """Return token IDs as a Python list."""
        return list(self.data)


class DummyModel:
    """Offline mock causal LM matching AutoModelForCausalLM.generate."""

    def generate(
        self, max_new_tokens: int = 512, **kwargs: Any
    ) -> list[DummyTensor]:
        """Return prompt token IDs followed by generated token IDs."""
        return [DummyTensor([1, 2, 3, 10, 11, 12])]


def test_tokenize_and_split_camel() -> None:
    """Verify CamelCase and snake_case tokenization for code search."""
    assert split_camel("HTTPServer2") == ["HTTP", "Server", "2"]
    tokens = tokenize_text("def build_http_server(HTTPServer2):")
    assert "build" in tokens
    assert "http" in tokens
    assert "server" in tokens
    assert "httpserver2" in tokens


def test_index_and_retrieve(tmp_path: Path) -> None:
    """Verify indexing Python + Markdown files and BM25 retrieval."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()

    py_file = raw_dir / "engine.py"
    py_file.write_text(
        "def run_paged_attention():\n    return 'paged attention'\n",
        encoding="utf-8",
    )
    md_file = raw_dir / "guide.md"
    md_file.write_text(
        "# LoRA Adapter Guide\nConfigure LoRA adapters in vLLM.\n",
        encoding="utf-8",
    )

    chunks = build_index(raw_dir, proc_dir, max_chunk_size=500)
    assert len(chunks) == 2
    assert not (proc_dir / "index.json").exists()
    assert (proc_dir / "bm25.pkl").is_file()

    # Second run with 1 modified file: reuses engine.py, re-indexes guide.md
    md_file.write_text(
        "# LoRA Adapter Guide\nUpdated LoRA configuration with rank 16.\n",
        encoding="utf-8",
    )
    updated_chunks = build_index(raw_dir, proc_dir, max_chunk_size=500)
    assert len(updated_chunks) == 2

    retriever = load_retriever(proc_dir)
    assert retriever is not None
    retriever.k = 1
    res = search_chunks("rank 16", retriever)
    assert len(res) == 1
    assert res[0].file_path == str(md_file)


def test_evaluator_iou_and_recall() -> None:
    """Verify IoU calculation, span validation, and Recall@k computation."""
    src_a = MinimalSource(
        file_path="a.py", first_character_index=0, last_character_index=100
    )
    src_b = MinimalSource(
        file_path="a.py", first_character_index=50, last_character_index=150
    )
    src_c = MinimalSource(
        file_path="b.py", first_character_index=0, last_character_index=100
    )
    assert abs(compute_iou(src_a, src_b) - (50 / 150)) < 1e-6
    assert compute_iou(src_a, src_c) == 0.0

    student = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="test?",
                retrieved_sources=[src_b],
            )
        ],
        k=5,
    )
    assert validate_student_sources(student) is True

    overlong = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="test?",
                retrieved_sources=[
                    MinimalSource(
                        file_path="a.py",
                        first_character_index=0,
                        last_character_index=2001,
                    )
                ],
            )
        ],
        k=5,
    )
    assert validate_student_sources(overlong) is False

    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="test?",
                sources=[src_a],
                answer="ans",
            )
        ]
    )
    scores = evaluate_search_results(student, dataset, ks=(1, 5))
    assert scores == {1: 1.0, 5: 1.0}


def test_generator_context_and_answer(tmp_path: Path) -> None:
    """Verify build_context, generate_answer, and answer_on_dataset."""
    doc = tmp_path / "doc.md"
    doc.write_text("vLLM supports speculative decoding.", encoding="utf-8")
    src = MinimalSource(
        file_path=str(doc), first_character_index=0, last_character_index=35
    )

    ctx = build_context([src])
    assert "vLLM supports speculative decoding." in ctx

    tokenizer = DummyTokenizer()
    model = DummyModel()
    ans = generate_answer("What does vLLM support?", [src], tokenizer, model)
    assert ans == "Mocked grounded answer."

    sr = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="What does vLLM support?",
                retrieved_sources=[src],
            )
        ],
        k=1,
    )
    out = answer_on_dataset(sr, tokenizer, model)
    assert len(out.search_results) == 1
    assert out.search_results[0].answer == "Mocked grounded answer."


def test_loaders_and_cli_edge_cases(tmp_path: Path) -> None:
    """Verify loaders and CLI methods never crash on invalid inputs."""
    assert load_retriever(tmp_path) is None
    assert load_dataset(tmp_path / "missing.json") is None
    assert load_search_results(tmp_path / "missing.json") is None

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert load_dataset(bad_json) is None
    assert load_search_results(bad_json) is None

    cli = RagCLI()
    cli.raw_dir = tmp_path / "nonexistent_raw"
    cli.processed_dir = tmp_path / "nonexistent_proc"

    # Degenerate CLI calls must return cleanly without exceptions
    cli.index(max_chunk_size="invalid")  # type: ignore[arg-type]
    cli.index(max_chunk_size=5000)
    cli.search("", k=5)
    cli.search("query", k=0)
    cli.search("query", k="bad")  # type: ignore[arg-type]
    cli.search("query", k=3)
    cli.search_dataset("", k=5, save_directory="")
    cli.search_dataset("missing.json", k=0, save_directory="out")
    cli.answer("", k=5)
    cli.answer("query", k=0)
    cli.answer_dataset("", "")
    cli.evaluate("", "")
    cli.evaluate(str(bad_json), str(bad_json))

    chunks = [
        ChunkData(
            file_path="f.py",
            first_character_index=0,
            last_character_index=10,
            content="def foo():",
        )
    ]
    retriever = build_retriever(chunks)
    ds = RagDataset(rag_questions=[UnansweredQuestion(question="   ")])
    empty_res = search_on_dataset(ds, retriever, k=5)
    assert empty_res.search_results[0].retrieved_sources == []
    assert json.loads(empty_res.model_dump_json())["k"] == 5
