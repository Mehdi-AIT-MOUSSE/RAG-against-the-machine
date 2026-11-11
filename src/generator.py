"""Answer generation using a local Hugging Face causal language model."""

from pathlib import Path
from typing import Any
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.loader import load_chunks
from src.models import (
    MinimalAnswer,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
SYSTEM_PROMPT = (
    "You are a concise technical assistant for the vLLM codebase. "
    "Answer the user's question directly and accurately using ONLY the "
    "provided source snippets. Do not invent facts outside the context."
)


def load_llm(model_name: str = DEFAULT_MODEL) -> tuple[Any, Any] | None:
    """Load the tokenizer and causal LM."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto")
        return tokenizer, model
    except Exception as err:
        print(f"Failed to load model {model_name}: {err}")
        return None


def build_context(sources: list[MinimalSource]) -> str:
    """Read and format the retrieved source spans from chunks.json."""
    chunks_map = load_chunks()
    blocks: list[str] = []
    for src in sources:
        key = (
            f"{src.file_path}:"
            f"{src.first_character_index}:{src.last_character_index}"
        )
        chunk = chunks_map.get(key)
        snippet = chunk.content.strip() if chunk else ""
        if not snippet:
            try:
                text = Path(src.file_path).read_text(encoding="utf-8")
                snippet = text[
                    src.first_character_index:src.last_character_index
                ].strip()
            except OSError:
                continue
        if snippet:
            blocks.append(f"[{src.file_path}]\n{snippet}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(
    query: str,
    sources: list[MinimalSource],
    tokenizer: Any,
    model: Any,
    max_new_tokens: int = 512,
) -> str:
    """Generate a grounded answer for a query from retrieved sources."""
    context = build_context(sources)
    if not context:
        return "No relevant context was found to answer this question."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query} /no_think",
        },
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt")
    response_ids = model.generate(
        **inputs, max_new_tokens=max_new_tokens
    )[0][len(inputs.input_ids[0]):].tolist()
    response: str = tokenizer.decode(response_ids, skip_special_tokens=True)
    return response.split("</think>")[-1].strip()


def answer_on_dataset(
    search_results: StudentSearchResults,
    tokenizer: Any,
    model: Any,
) -> StudentSearchResultsAndAnswer:
    """Generate grounded answers for every entry in StudentSearchResults."""
    answers: list[MinimalAnswer] = []
    for item in tqdm(
        search_results.search_results, desc="Generating answers"
    ):
        ans = (
            generate_answer(
                item.question,
                item.retrieved_sources,
                tokenizer,
                model,
            )
            if item.question.strip() and item.retrieved_sources
            else ""
        )
        answers.append(
            MinimalAnswer(
                question_id=item.question_id,
                question=item.question,
                retrieved_sources=item.retrieved_sources,
                answer=ans,
            )
        )
    return StudentSearchResultsAndAnswer(
        search_results=answers, k=search_results.k
    )
