"""Tests for the base parser extraction utilities."""

import pytest

from src.parsers.base_parser import BaseCustomParser


# Create a minimal concrete subclass for testing the static methods
class _TestParser(BaseCustomParser):
    def parse_generate_answer(self, state, texts):
        return []

    def parse_aggregation_answer(self, states, texts):
        return {}

    def parse_improve_answer(self, state, texts):
        return {}

    def parse_validation_answer(self, state, texts):
        return True

    def parse_score_answer(self, states, texts):
        return []


class TestExtractTag:
    def test_basic_extraction(self):
        text = "Some text <Answer>hello world</Answer> more text"
        result = BaseCustomParser._extract_tag(text, "Answer")
        assert result == "hello world"

    def test_multiline_content(self):
        text = "<Summary>\nline 1\nline 2\n</Summary>"
        result = BaseCustomParser._extract_tag(text, "Summary")
        assert "line 1" in result
        assert "line 2" in result

    def test_tag_not_found(self):
        text = "no tags here"
        result = BaseCustomParser._extract_tag(text, "Answer")
        assert result is None


class TestExtractJson:
    def test_fenced_json(self):
        text = 'Here is the result:\n```json\n{"key": "value"}\n```'
        result = BaseCustomParser._extract_json(text)
        assert result == {"key": "value"}

    def test_raw_json_object(self):
        text = 'The answer is {"score": 42}'
        result = BaseCustomParser._extract_json(text)
        assert result == {"score": 42}

    def test_no_json(self):
        text = "just plain text"
        result = BaseCustomParser._extract_json(text)
        assert result is None


class TestExtractNumber:
    def test_integer(self):
        result = BaseCustomParser._extract_number("The score is 42")
        assert result == 42.0

    def test_float(self):
        result = BaseCustomParser._extract_number("Score: 3.14")
        assert result == 3.14

    def test_no_number(self):
        result = BaseCustomParser._extract_number("no numbers here")
        assert result is None
