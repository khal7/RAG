
"""Evaluation helpers: IoU, per-question score and recall@k."""
from src.chunking.model import (
    MinimalSource, AnsweredQuestion, StudentSearchResults)
from src.retrieval.dataset import load_dataset
import json
from pathlib import Path


def iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Return the intersection over union of two character ranges.

    Args:
        a_start: Start of the first range.
        a_end: End of the first range.
        b_start: Start of the second range.
        b_end: End of the second range.

    Returns:
        A value between 0.0 (no overlap) and 1.0 (identical ranges).
    """
    shared = max(0, min(a_end, b_end) - max(a_start, b_start))
    total = (a_end - a_start) + (b_end - b_start) - shared
    if total == 0:
        return 0.0
    return shared / total


def score_question(found: list[MinimalSource],
                   truth: list[MinimalSource],
                   k: int) -> float:
    """Return the share of true sources found in the first k results.

    A true source is found when a result has the same file path and an
    IoU of at least 0.05 with it.

    Args:
        found: Sources returned by the search, best first.
        truth: Reference sources of the question.
        k: Number of results to consider.

    Returns:
        The fraction of true sources found, or 0.0 if there are none.
    """
    found_count = 0
    if not truth:
        return 0.0

    for t in truth:
        for f in found[:k]:
            overlap = iou(t.first_character_index,
                          t.last_character_index,
                          f.first_character_index,
                          f.last_character_index)
            if t.file_path == f.file_path and overlap >= 0.05:
                found_count += 1
                break
    return found_count / len(truth)


def recall_at_k(results_path: Path, dataset_path: Path, k: int) -> float:
    """Compute the recall@k of a results file against an answer key.

    Args:
        results_path: Path to the student search results JSON.
        dataset_path: Path to the answered questions JSON.
        k: Number of results to consider per question.

    Returns:
        The average per-question score, between 0.0 and 1.0.
    """
    score = 0.0
    with open(results_path, 'r', encoding="utf-8") as file:
        data = StudentSearchResults(**json.load(file))

    mine = {d.question_id: d.retrieved_sources for d in data.search_results}
    questions = load_dataset(dataset_path)
    if not questions:
        return 0.0

    for q in questions:
        my_guess = mine.get(q.question_id, [])
        if isinstance(q, AnsweredQuestion):
            score += score_question(my_guess, q.sources, k)
    return score / len(questions)
