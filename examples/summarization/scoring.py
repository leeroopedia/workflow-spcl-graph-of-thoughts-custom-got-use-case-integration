"""
Scoring functions for the summarization example.

Provides local (non-LLM) scoring based on ROUGE-L and length,
plus a ground truth evaluator.
"""

from typing import Dict

from src.scoring.scoring import compute_rouge_l, FALLBACK_SCORE


def summarization_score(state: Dict) -> float:
    """Score a summary using ROUGE-L against ground truth (if available)
    combined with a length penalty.

    Lower scores are better (following the GoT sorting convention where
    lower = fewer errors). This is controlled by KeepBestN(higher_is_better=False).

    Scoring formula:
        error = (1 - rouge_l) * 100 + length_penalty

    Args:
        state: Thought state dict with keys:
            - current: The generated summary text.
            - ground_truth: Optional reference summary.
            - original: Original text (used for length ratio).

    Returns:
        Float score where lower is better.
    """
    current = state.get("current", "")
    if not current:
        return FALLBACK_SCORE

    score = 0.0

    # ROUGE-L component (if ground truth available)
    ground_truth = state.get("ground_truth", "")
    if ground_truth:
        rouge = compute_rouge_l(current, ground_truth)
        score += (1.0 - rouge) * 100.0
    else:
        # Without ground truth, use a basic quality heuristic
        # Penalize very short or very long summaries
        original = state.get("original", "")
        if original:
            orig_words = len(original.split())
            curr_words = len(current.split())
            # Target compression ratio: ~20-30% of original
            target = orig_words * 0.25
            deviation = abs(curr_words - target)
            score += deviation * 0.5

    # Length penalty: penalize summaries under 10 or over 100 words
    word_count = len(current.split())
    if word_count < 10:
        score += (10 - word_count) * 5.0
    elif word_count > 100:
        score += (word_count - 100) * 2.0

    return score


def summarization_ground_truth(state: Dict) -> bool:
    """Evaluate whether a summary meets minimum quality threshold.

    Uses ROUGE-L >= 0.3 as the acceptance threshold.

    Args:
        state: Thought state dict with "current" and "ground_truth" keys.

    Returns:
        True if the summary achieves sufficient ROUGE-L score.
    """
    current = state.get("current", "")
    ground_truth = state.get("ground_truth", "")

    if not current or not ground_truth:
        return False

    rouge = compute_rouge_l(current, ground_truth)
    return rouge >= 0.3
