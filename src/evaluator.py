"""Evaluation metrics (Recall@k with IoU >= 0.05) for retrieval results."""

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05
MAX_CONTEXT_LENGTH = 2000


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


def compute_iou(pred: MinimalSource, gt: MinimalSource) -> float:
    """Compute character-span Intersection over Union in the same file."""
    if pred.file_path != gt.file_path:
        return 0.0

    starts = (pred.first_character_index, gt.first_character_index)
    ends = (pred.last_character_index, gt.last_character_index)

    inter = min(ends) - max(starts)
    if inter <= 0:
        return 0.0

    union = max(ends) - min(starts)
    return inter / union if union > 0 else 0.0


def evaluate_search_results(
    student_results: StudentSearchResults,
    dataset: RagDataset,
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[int, float] | None:
    """Compute average Recall@k across all ground-truth AnsweredQuestions."""
    gt_questions = [
        q for q in dataset.rag_questions if isinstance(q, AnsweredQuestion)
    ]
    if not gt_questions:
        print(
            "Dataset contains no ground-truth sources "
            "(expected AnsweredQuestions)."
        )
        return None

    pred_map = {
        r.question_id: r.retrieved_sources
        for r in student_results.search_results
    }
    scores = {k: 0.0 for k in ks}

    for gt_q in gt_questions:
        preds = pred_map.get(gt_q.question_id, [])
        gt_src = gt_q.sources[0]
        found = False

        for k in ks:
            if found:
                scores[k] += 1
                continue

            for pred_src in preds[:k]:
                if compute_iou(pred_src, gt_src) >= IOU_THRESHOLD:
                    found = True
                    scores[k] += 1
                    break

    for k in ks:
        scores[k] = scores[k] / len(gt_questions)

    return scores
