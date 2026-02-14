"""
Scoring functions for evaluating thought states.

This module provides example scoring functions that can be passed to the
Score operation. Each function takes a thought state dict and returns a
float score.

For your custom use case, implement domain-specific scoring following
the same signature: (state: Dict) -> float

Two scoring modes exist in the GoT framework:
    1. Local (programmatic): Pass a callable to Score(scoring_function=fn).
       Faster and cheaper — no LLM calls needed.
    2. LLM-based: Leave scoring_function=None and implement score_prompt
       in your Prompter + parse_score_answer in your Parser.
       Better for subjective quality evaluation.
"""

import logging
from collections import Counter
from typing import Callable, Dict, List, Union

logger = logging.getLogger(__name__)

# Sentinel score returned when parsing fails
FALLBACK_SCORE = 1000.0


def compute_rouge_l(prediction: str, reference: str) -> float:
    """Compute ROUGE-L F1 score between prediction and reference.

    Uses longest common subsequence (LCS) to measure overlap.
    Returns a score in [0, 1] where higher is better.

    Args:
        prediction: Generated summary text.
        reference: Ground truth reference text.

    Returns:
        ROUGE-L F1 score as a float.
    """
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    # LCS via dynamic programming
    m, n = len(pred_tokens), len(ref_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_tokens[i - 1] == ref_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_length = dp[m][n]
    precision = lcs_length / m if m > 0 else 0.0
    recall = lcs_length / n if n > 0 else 0.0

    if precision + recall == 0:
        return 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def make_length_scorer(
    target_length: int, penalty_per_word: float = 0.1
) -> Callable[[Dict], float]:
    """Create a scoring function that penalizes deviation from target length.

    Lower scores are better (error-counting convention used by GoT examples).

    Args:
        target_length: Desired word count for the output.
        penalty_per_word: Penalty per word of deviation from target.

    Returns:
        Scoring function (state_dict -> float).

    Example:
        >>> scorer = make_length_scorer(target_length=50)
        >>> score = scorer({"current": "This is a short summary."})
    """

    def scorer(state: Dict) -> float:
        current = state.get("current", "")
        if not current:
            return FALLBACK_SCORE
        word_count = len(current.split())
        deviation = abs(word_count - target_length)
        return deviation * penalty_per_word

    return scorer


def make_ground_truth_checker(
    rouge_threshold: float = 0.3,
) -> Callable[[Dict], bool]:
    """Create a ground truth evaluator based on ROUGE-L threshold.

    Used with the GroundTruth operation to mark thoughts as solved.

    Args:
        rouge_threshold: Minimum ROUGE-L F1 score to consider correct.

    Returns:
        Ground truth evaluator function (state_dict -> bool).
    """

    def checker(state: Dict) -> bool:
        current = state.get("current", "")
        ground_truth = state.get("ground_truth", "")
        if not current or not ground_truth:
            return False
        score = compute_rouge_l(current, ground_truth)
        return score >= rouge_threshold

    return checker
