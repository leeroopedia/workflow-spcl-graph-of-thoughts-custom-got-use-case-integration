#!/usr/bin/env python3
"""
Plot comparison results from a summarization benchmark run.

Reads JSON result files from a results directory and generates a
comparison boxplot across reasoning methods.

Usage:
    python scripts/plot_results.py --results-dir results/summarization/chatgpt/2024-01-01_12-00-00
    python scripts/plot_results.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

try:
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.use("Agg")
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    logger.warning("matplotlib not installed; plotting disabled")


def load_results(results_dir: str) -> Dict[str, List[Dict]]:
    """Load all JSON result files from a results directory.

    Args:
        results_dir: Path to the results directory.

    Returns:
        Dict mapping method names to lists of result dicts.
    """
    results_path = Path(results_dir)
    if not results_path.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    method_results: Dict[str, List[Dict]] = {}

    for json_file in sorted(results_path.glob("sample_*_*.json")):
        # Parse filename: sample_{id}_{method}.json
        parts = json_file.stem.split("_")
        if len(parts) >= 3:
            method = "_".join(parts[2:])
        else:
            method = "unknown"

        with open(json_file, "r") as f:
            data = json.load(f)

        if method not in method_results:
            method_results[method] = []
        method_results[method].append(data)

    logger.info(
        "Loaded results for methods: %s", list(method_results.keys())
    )
    return method_results


def extract_scores(method_results: Dict[str, List[Dict]]) -> Dict[str, List[float]]:
    """Extract final scores from result data.

    Looks for score values in the operation graph output.

    Args:
        method_results: Dict from load_results().

    Returns:
        Dict mapping method names to lists of scores.
    """
    method_scores: Dict[str, List[float]] = {}

    for method, results_list in method_results.items():
        scores = []
        for result in results_list:
            # Navigate the result JSON to find scores
            # The structure depends on Controller.output_graph format
            if isinstance(result, dict):
                # Look for score in the last operation's thoughts
                ops = result.get("operations", [])
                if ops:
                    last_op = ops[-1]
                    thoughts = last_op.get("thoughts", [])
                    for thought in thoughts:
                        score = thought.get("score")
                        if score is not None:
                            scores.append(score)

            if not scores:
                # Fallback: look for any "score" key recursively
                score = _find_score(result)
                if score is not None:
                    scores.append(score)

        method_scores[method] = scores

    return method_scores


def _find_score(obj, depth: int = 0) -> float:
    """Recursively search for a 'score' key in nested data."""
    if depth > 10:
        return None
    if isinstance(obj, dict):
        if "score" in obj and isinstance(obj["score"], (int, float)):
            return obj["score"]
        for v in obj.values():
            result = _find_score(v, depth + 1)
            if result is not None:
                return result
    elif isinstance(obj, list):
        for item in obj:
            result = _find_score(item, depth + 1)
            if result is not None:
                return result
    return None


def plot_comparison(
    method_scores: Dict[str, List[float]],
    output_path: str,
    title: str = "Reasoning Method Comparison",
) -> None:
    """Generate a boxplot comparing scores across methods.

    Args:
        method_scores: Dict mapping method names to score lists.
        output_path: Path to save the PDF plot.
        title: Plot title.
    """
    if not HAS_MATPLOTLIB:
        logger.error("matplotlib required for plotting")
        return

    methods_order = ["io", "cot", "tot", "got"]
    ordered_methods = [m for m in methods_order if m in method_scores]
    ordered_methods += [m for m in method_scores if m not in ordered_methods]

    data = [method_scores.get(m, []) for m in ordered_methods]

    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(data, labels=ordered_methods, patch_artist=True)

    colors = ["#FF9999", "#99CCFF", "#99FF99", "#FFCC99"]
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(colors[i % len(colors)])

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Reasoning Method", fontsize=12)
    ax.set_ylabel("Score (lower is better)", fontsize=12)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Plot saved to %s", output_path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        required=True,
        help="Path to the results directory from a benchmark run",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for the plot PDF (default: {results_dir}/comparison.pdf)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Summarization: Reasoning Method Comparison",
        help="Plot title",
    )
    args = parser.parse_args()

    # Load and process results
    method_results = load_results(args.results_dir)
    method_scores = extract_scores(method_results)

    for method, scores in method_scores.items():
        logger.info(
            "  %s: %d scores, mean=%.2f",
            method,
            len(scores),
            sum(scores) / len(scores) if scores else 0,
        )

    # Generate plot
    output_path = args.output or str(
        Path(args.results_dir) / "comparison.pdf"
    )
    plot_comparison(method_scores, output_path, title=args.title)


if __name__ == "__main__":
    main()
