"""Answer generation using a local Hugging Face causal language model."""

from pathlib import Path
from typing import Any
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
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


def load_llm(
    model_name: str = DEFAULT_MODEL,
) -> tuple[Any, Any, str] | None:
    """Load the tokenizer and causal LM onto GPU or CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # float32 on CPU avoids slow software-emulated bfloat16 on x86 CPUs
    dtype = "auto" if device == "cuda" else torch.float32
    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=dtype
            )
        except OSError:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, local_files_only=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=dtype, local_files_only=True
            )
        model = model.to(device)
        model.eval()
        return tokenizer, model, device
    except Exception as err:
        print(f"Failed to load model {model_name}: {err}")
        return None


def build_context(
    sources: list[MinimalSource], max_chars: int = 4000
) -> str:
    """Read and format the top retrieved source spans within a char budget."""
    blocks: list[str] = []
    total = 0
    for src in sources:
        try:
            text = Path(src.file_path).read_text(encoding="utf-8")
            snippet = text[
                src.first_character_index:src.last_character_index
            ].strip()
            if not snippet:
                continue
            block = f"[{src.file_path}]\n{snippet}"
            if total + len(block) > max_chars and blocks:
                break
            blocks.append(block[:max_chars - total])
            total += len(blocks[-1])
            if total >= max_chars:
                break
        except OSError:
            continue
    return "\n\n---\n\n".join(blocks)


def generate_answer(
    query: str,
    sources: list[MinimalSource],
    tokenizer: Any,
    model: Any,
    device: str,
    max_input_tokens: int = 2048,
    max_new_tokens: int = 128,
) -> str:
    """Generate a grounded answer for a query from retrieved sources."""
    context = build_context(sources)
    if not context:
        return "No relevant context was found to answer this question."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}",
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = output_ids[0][inputs.input_ids.shape[1]:]
    answer: str = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()
    return answer


def answer_on_dataset(
    search_results: StudentSearchResults,
    tokenizer: Any,
    model: Any,
    device: str,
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
                device,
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
