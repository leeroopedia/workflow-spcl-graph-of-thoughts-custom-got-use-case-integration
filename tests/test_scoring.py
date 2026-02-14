"""Tests for scoring functions."""

import pytest

from src.scoring.scoring import compute_rouge_l, make_length_scorer, make_ground_truth_checker


class TestRougeL:
    def test_identical_strings(self):
        score = compute_rouge_l("the cat sat on the mat", "the cat sat on the mat")
        assert score == 1.0

    def test_no_overlap(self):
        score = compute_rouge_l("hello world", "foo bar baz")
        assert score == 0.0

    def test_partial_overlap(self):
        score = compute_rouge_l("the cat sat", "the cat ran and sat")
        assert 0.0 < score < 1.0

    def test_empty_prediction(self):
        score = compute_rouge_l("", "some reference text")
        assert score == 0.0

    def test_empty_reference(self):
        score = compute_rouge_l("some prediction", "")
        assert score == 0.0


class TestLengthScorer:
    def test_exact_target(self):
        scorer = make_length_scorer(target_length=5, penalty_per_word=1.0)
        score = scorer({"current": "one two three four five"})
        assert score == 0.0

    def test_over_target(self):
        scorer = make_length_scorer(target_length=3, penalty_per_word=1.0)
        score = scorer({"current": "one two three four five"})
        assert score == 2.0

    def test_empty_current(self):
        scorer = make_length_scorer(target_length=10)
        score = scorer({"current": ""})
        assert score == 1000.0


class TestGroundTruthChecker:
    def test_above_threshold(self):
        checker = make_ground_truth_checker(rouge_threshold=0.3)
        result = checker({
            "current": "the cat sat on the mat",
            "ground_truth": "the cat sat on the mat",
        })
        assert result is True

    def test_below_threshold(self):
        checker = make_ground_truth_checker(rouge_threshold=0.9)
        result = checker({
            "current": "hello world",
            "ground_truth": "the cat sat on the mat and looked at the dog",
        })
        assert result is False

    def test_missing_ground_truth(self):
        checker = make_ground_truth_checker()
        result = checker({"current": "some text"})
        assert result is False
