#!/usr/bin/env python3
"""
Run the text summarization example using Graph of Thoughts.

This script demonstrates the full custom GoT use case integration by
running multiple reasoning approaches (IO, CoT, ToT, GoT) on a small
summarization dataset and comparing their results.

Usage:
    python scripts/run_example.py --config config/default.yaml
    python scripts/run_example.py --methods io cot --samples 0 1
    python scripts/run_example.py --help

Prerequisites:
    - pip install -r requirements.txt
    - Set OPENAI_API_KEY environment variable (or configure in model_config.json)
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Callable, Dict, List

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph_of_thoughts.controller import Controller
from graph_of_thoughts.language_models import ChatGPT
from graph_of_thoughts.operations import GraphOfOperations

from examples.summarization.prompter import SummarizationPrompter
from examples.summarization.parser import SummarizationParser
from examples.summarization.scoring import summarization_score
from examples.summarization import graphs
from src.utils.config import load_config
from src.utils.data import load_dataset_csv
from src.utils.results import setup_results_dir, save_run_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Map method names to graph builder functions
METHOD_MAP: Dict[str, Callable[[], GraphOfOperations]] = {
    "io": graphs.io,
    "cot": graphs.cot,
    "tot": graphs.tot,
    "got": graphs.got,
}


def run(
    data_ids: List[int],
    methods: List[Callable[[], GraphOfOperations]],
    method_names: List[str],
    budget: float,
    lm_name: str,
    config_path: str,
    dataset_path: str,
    results_dir: Path,
) -> float:
    """Run the summarization benchmark across samples and methods.

    Follows the GoT example pattern: iterate over samples × methods,
    manage budget, serialize per-sample results as JSON.

    Args:
        data_ids: Sample indices to evaluate.
        methods: List of graph builder functions.
        method_names: Human-readable names for each method.
        budget: Maximum LLM API spend in USD.
        lm_name: Language model config key.
        config_path: Path to model config JSON.
        dataset_path: Path to dataset CSV.
        results_dir: Path to output directory.

    Returns:
        Total cost in USD across all runs.
    """
    # Load dataset
    samples = load_dataset_csv(
        dataset_path,
        input_field="text",
        ground_truth_field="summary",
    )

    orig_budget = budget
    prompter = SummarizationPrompter()
    parser = SummarizationParser()

    for sample_id in data_ids:
        if sample_id >= len(samples):
            logger.warning("Sample ID %d out of range, skipping", sample_id)
            continue

        sample = samples[sample_id]
        logger.info("=== Sample %d ===", sample_id)

        for method_fn, method_name in zip(methods, method_names):
            if budget <= 0:
                logger.warning("Budget exhausted (spent $%.4f)", orig_budget)
                return orig_budget - budget

            logger.info("  Method: %s", method_name)

            # Initialize language model (fresh per run for cost tracking)
            lm = ChatGPT(config_path, model_name=lm_name, cache=False)

            # Build the graph
            graph = method_fn()

            # Set up initial problem parameters (becomes root Thought state)
            problem_parameters = {
                "original": sample["input"],
                "current": "",
                "method": method_name,
                "phase": "decompose" if method_name == "got" else "summarize",
            }
            if "ground_truth" in sample:
                problem_parameters["ground_truth"] = sample["ground_truth"]

            # Create and run the controller
            controller = Controller(
                lm, graph, prompter, parser, problem_parameters
            )

            try:
                controller.run()
            except Exception as e:
                logger.error(
                    "  Error running %s on sample %d: %s",
                    method_name, sample_id, e,
                )
                continue

            # Collect results
            final_thoughts = controller.get_final_thoughts()

            # Output results
            output_path = str(
                results_dir / f"sample_{sample_id}_{method_name}.json"
            )
            controller.output_graph(output_path)

            # Log summary
            cost = lm.cost
            budget -= cost
            logger.info(
                "  Cost: $%.4f | Budget remaining: $%.4f",
                cost, budget,
            )

            if final_thoughts:
                for thought_list in final_thoughts:
                    for thought in thought_list:
                        logger.info(
                            "  Result: %s",
                            thought.state.get("current", "")[:100] + "...",
                        )
                        if thought.compared_to_ground_truth:
                            logger.info("  Solved: %s", thought.solved)

    total_cost = orig_budget - budget
    logger.info("Total cost: $%.4f", total_cost)
    return total_cost


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHOD_MAP.keys()),
        default=None,
        help="Reasoning methods to run (default: from config)",
    )
    parser.add_argument(
        "--samples",
        nargs="+",
        type=int,
        default=None,
        help="Sample IDs to evaluate (default: from config or all)",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="Max LLM API budget in USD (default: from config)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Language model config key (default: from config)",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Resolve settings (CLI overrides config)
    method_names = args.methods or config.get("problem", {}).get(
        "methods", ["io", "cot", "tot", "got"]
    )
    methods = [METHOD_MAP[m] for m in method_names]

    budget = args.budget or config.get("problem", {}).get("budget", 5.0)
    lm_name = args.model or config.get("language_model", {}).get(
        "model_name", "chatgpt"
    )
    config_path = config.get("language_model", {}).get(
        "config_path", "config/model_config.json"
    )
    dataset_path = config.get("data", {}).get(
        "path", "examples/summarization/data/samples.csv"
    )

    # Determine sample IDs
    sample_ids = args.samples
    if sample_ids is None:
        sample_ids = config.get("data", {}).get("sample_ids")
    if sample_ids is None:
        # Default: all samples
        all_samples = load_dataset_csv(
            dataset_path, input_field="text"
        )
        sample_ids = list(range(len(all_samples)))

    # Setup results directory
    problem_name = config.get("problem", {}).get("name", "summarization")
    results_dir = setup_results_dir(
        base_dir=config.get("output", {}).get("results_dir", "results"),
        problem_name=problem_name,
        model_name=lm_name,
    )
    save_run_config(results_dir, config)

    logger.info("Running %s with methods: %s", problem_name, method_names)
    logger.info("Samples: %s | Budget: $%.2f", sample_ids, budget)

    # Run the benchmark
    total_cost = run(
        data_ids=sample_ids,
        methods=methods,
        method_names=method_names,
        budget=budget,
        lm_name=lm_name,
        config_path=config_path,
        dataset_path=dataset_path,
        results_dir=results_dir,
    )

    logger.info("Done! Results saved to %s", results_dir)
    logger.info("Total API cost: $%.4f", total_cost)


if __name__ == "__main__":
    main()
