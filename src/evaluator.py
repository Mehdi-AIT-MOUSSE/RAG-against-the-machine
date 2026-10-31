"""Evaluation metrics (Recall@k with IoU >= 0.05) for retrieval results."""

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05
MAX_CONTEXT_LENGTH = 2000


def compute_iou(pred: MinimalSource, gt: MinimalSource) -> float:
    """Compute character-span Intersection over Union in the same file."""
    if pred.file_path != gt.file_path:
        return 0.0
    inter_start = max(pred.first_character_index, gt.first_character_index)
    inter_end = min(pred.last_character_index, gt.last_character_index)
    inter = max(0, inter_end - inter_start)
    if inter <= 0:
        return 0.0
    pred_len = max(0, pred.last_character_index - pred.first_character_index)
    gt_len = max(0, gt.last_character_index - gt.first_character_index)
    union = pred_len + gt_len - inter
    return inter / union if union > 0 else 0.0


def validate_student_sources(
    student_results: StudentSearchResults,
    max_context_length: int = MAX_CONTEXT_LENGTH,
) -> bool:
    """Return True if all retrieved sources respect max_context_length."""
    for item in student_results.search_results:
        for src in item.retrieved_sources:
            span = src.last_character_index - src.first_character_index
            if span < 0 or span > max_context_length:
                return False
    return True


def evaluate_search_results(
    student_results: StudentSearchResults,
    dataset: RagDataset,
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[int, float] | None:
    """Compute average Recall@k across all ground-truth AnsweredQuestions."""
    gt_map: dict[str, AnsweredQuestion] = {
        q.question_id: q
        for q in dataset.rag_questions
        if isinstance(q, AnsweredQuestion)
    }
    if not gt_map:
        print(
            "Dataset contains no ground-truth sources "
            "(expected AnsweredQuestions)."
        )
        return None

    pred_map = {
        item.question_id: item.retrieved_sources
        for item in student_results.search_results
    }

    scores: dict[int, float] = {}
    for k in ks:
        recalls: list[float] = []
        for q_id, gt_q in gt_map.items():
            if not gt_q.sources:
                recalls.append(1.0)
                continue
            preds = pred_map.get(q_id, [])[:k]
            found = sum(
                1
                for gs in gt_q.sources
                if any(compute_iou(ps, gs) >= IOU_THRESHOLD for ps in preds)
            )
            recalls.append(found / len(gt_q.sources))
        scores[k] = sum(recalls) / len(recalls)
    return scores

