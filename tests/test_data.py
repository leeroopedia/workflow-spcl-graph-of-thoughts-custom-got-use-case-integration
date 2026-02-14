"""Tests for data loading utilities."""

import csv
import json
import os
import tempfile

import pytest

from src.utils.data import load_dataset_csv, load_dataset_json


@pytest.fixture
def csv_file():
    """Create a temporary CSV dataset."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["text", "summary"])
        writer.writeheader()
        writer.writerow({"text": "Hello world", "summary": "Greeting"})
        writer.writerow({"text": "Foo bar baz", "summary": "Words"})
        path = f.name
    yield path
    os.unlink(path)


@pytest.fixture
def json_file():
    """Create a temporary JSON dataset."""
    data = [
        {"text": "Hello world", "summary": "Greeting"},
        {"text": "Foo bar baz", "summary": "Words"},
    ]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as f:
        json.dump(data, f)
        path = f.name
    yield path
    os.unlink(path)


class TestLoadCSV:
    def test_basic_load(self, csv_file):
        samples = load_dataset_csv(csv_file, input_field="text")
        assert len(samples) == 2
        assert samples[0]["input"] == "Hello world"
        assert samples[0]["id"] == 0

    def test_with_ground_truth(self, csv_file):
        samples = load_dataset_csv(
            csv_file, input_field="text", ground_truth_field="summary"
        )
        assert samples[0]["ground_truth"] == "Greeting"

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_dataset_csv("/nonexistent/path.csv")


class TestLoadJSON:
    def test_basic_load(self, json_file):
        samples = load_dataset_json(json_file, input_field="text")
        assert len(samples) == 2
        assert samples[1]["input"] == "Foo bar baz"

    def test_with_ground_truth(self, json_file):
        samples = load_dataset_json(
            json_file, input_field="text", ground_truth_field="summary"
        )
        assert samples[1]["ground_truth"] == "Words"

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_dataset_json("/nonexistent/path.json")
