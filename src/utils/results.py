"""
Result directory management and serialization.

Follows the GoT convention of timestamped result directories with
per-sample JSON output files and a copy of the run configuration.
"""

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)


def setup_results_dir(
    base_dir: str = "results",
    problem_name: str = "custom",
    model_name: str = "chatgpt",
) -> Path:
    """Create a timestamped results directory.

    Directory structure: {base_dir}/{problem_name}/{model_name}/{timestamp}/

    Args:
        base_dir: Root results directory.
        problem_name: Name of the problem domain.
        model_name: Name of the language model.

    Returns:
        Path to the created results directory.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_path = Path(base_dir) / problem_name / model_name / timestamp
    results_path.mkdir(parents=True, exist_ok=True)
    logger.info("Results directory: %s", results_path)
    return results_path


def save_run_config(
    results_dir: Path, config: Dict[str, Any]
) -> None:
    """Save a copy of the run configuration to the results directory.

    Args:
        results_dir: Path to the results directory.
        config: Configuration dictionary to save.
    """
    config_path = results_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)
    logger.info("Saved run config to %s", config_path)
