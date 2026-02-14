"""
Dataset loading utilities.

Supports CSV and JSON formats. Each sample is returned as a dict
with at minimum an input field and optionally a ground truth field.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def load_dataset_csv(
    path: str,
    input_field: str = "text",
    ground_truth_field: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load a CSV dataset.

    Args:
        path: Path to the CSV file.
        input_field: Column name containing the input text.
        ground_truth_field: Optional column name for ground truth.

    Returns:
        List of sample dicts with "id", "input", and optionally
        "ground_truth" keys.

    Raises:
        FileNotFoundError: If dataset file does not exist.
        KeyError: If required columns are missing.
    """
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    samples = []
    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if input_field not in row:
                raise KeyError(
                    f"Input field '{input_field}' not found in CSV columns: "
                    f"{list(row.keys())}"
                )
            sample: Dict[str, Any] = {
                "id": i,
                "input": row[input_field],
            }
            if ground_truth_field and ground_truth_field in row:
                sample["ground_truth"] = row[ground_truth_field]
            samples.append(sample)

    logger.info("Loaded %d samples from %s", len(samples), path)
    return samples


def load_dataset_json(
    path: str,
    input_field: str = "text",
    ground_truth_field: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load a JSON dataset.

    Expects a JSON array of objects at the top level.

    Args:
        path: Path to the JSON file.
        input_field: Key containing the input text.
        ground_truth_field: Optional key for ground truth.

    Returns:
        List of sample dicts with "id", "input", and optionally
        "ground_truth" keys.

    Raises:
        FileNotFoundError: If dataset file does not exist.
    """
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for i, item in enumerate(data):
        sample: Dict[str, Any] = {
            "id": i,
            "input": item.get(input_field, ""),
        }
        if ground_truth_field and ground_truth_field in item:
            sample["ground_truth"] = item[ground_truth_field]
        samples.append(sample)

    logger.info("Loaded %d samples from %s", len(samples), path)
    return samples
