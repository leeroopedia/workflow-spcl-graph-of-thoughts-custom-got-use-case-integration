#!/usr/bin/env python3
"""
Scaffold a new custom GoT use case.

Generates boilerplate files for a new problem domain, including
a Prompter, Parser, scoring module, graph topologies, and a run script.

Usage:
    python scripts/create_use_case.py --name sentiment_analysis
    python scripts/create_use_case.py --name qa_reasoning --methods io cot got
    python scripts/create_use_case.py --help
"""

import argparse
import logging
import sys
from pathlib import Path
from textwrap import dedent

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


PROMPTER_TEMPLATE = '''\
"""
{name_title} Prompter — concrete Prompter for {name_display}.

Implement your domain-specific prompts in each method below.
"""

from typing import Any, Dict, List

from src.prompters.base_prompter import BaseCustomPrompter


class {class_name}Prompter(BaseCustomPrompter):
    """{name_title} prompter implementation."""

    def __init__(self) -> None:
        super().__init__(few_shot_examples=[])

    def generate_prompt(self, num_branches: int, **kwargs: Any) -> str:
        current = kwargs.get("current", "")
        original = kwargs.get("original", "")
        # TODO: Implement your generation prompt
        return f"Process the following input:\\n{{original}}\\n\\nProvide your answer."

    def aggregation_prompt(self, state_dicts: List[Dict], **kwargs: Any) -> str:
        parts = [s.get("current", "") for s in state_dicts]
        # TODO: Implement your aggregation prompt
        return f"Merge these results: {{parts}}"

    def improve_prompt(self, **kwargs: Any) -> str:
        current = kwargs.get("current", "")
        # TODO: Implement your improvement prompt
        return f"Improve this result:\\n{{current}}"

    def validation_prompt(self, **kwargs: Any) -> str:
        current = kwargs.get("current", "")
        # TODO: Implement your validation prompt
        return f"Is this result valid?\\n{{current}}\\nAnswer: true or false"

    def score_prompt(self, state_dicts: List[Dict], **kwargs: Any) -> str:
        # TODO: Implement your scoring prompt (only needed for LLM-based scoring)
        return "Rate the quality of each result on a scale of 1-10."
'''

PARSER_TEMPLATE = '''\
"""
{name_title} Parser — concrete Parser for {name_display}.

Implement your domain-specific response parsing in each method below.
"""

from typing import Dict, List, Union

from src.parsers.base_parser import BaseCustomParser


class {class_name}Parser(BaseCustomParser):
    """{name_title} parser implementation."""

    def parse_generate_answer(self, state: Dict, texts: List[str]) -> List[Dict]:
        results = []
        for text in texts:
            new_state = {{**state}}
            answer = self._extract_tag(text, "Answer")
            new_state["current"] = answer if answer else text.strip()
            results.append(new_state)
        return results

    def parse_aggregation_answer(
        self, states: List[Dict], texts: List[str]
    ) -> Union[Dict, List[Dict]]:
        base = {{**states[0]}} if states else {{}}
        if texts:
            answer = self._extract_tag(texts[0], "Answer")
            base["current"] = answer if answer else texts[0].strip()
        return base

    def parse_improve_answer(self, state: Dict, texts: List[str]) -> Dict:
        new_state = {{**state}}
        if texts:
            answer = self._extract_tag(texts[0], "Answer")
            new_state["current"] = answer if answer else texts[0].strip()
        return new_state

    def parse_validation_answer(self, state: Dict, texts: List[str]) -> bool:
        if texts:
            return "true" in texts[0].lower()
        return True

    def parse_score_answer(
        self, states: List[Dict], texts: List[str]
    ) -> List[float]:
        scores = []
        for text in texts:
            val = self._extract_number(text)
            scores.append(val if val is not None else 5.0)
        while len(scores) < len(states):
            scores.append(5.0)
        return scores[:len(states)]
'''

SCORING_TEMPLATE = '''\
"""
Scoring functions for {name_display}.

Implement your domain-specific scoring logic below.
"""

from typing import Dict


def {name_snake}_score(state: Dict) -> float:
    """Score a result. Lower is better (GoT convention).

    Args:
        state: Thought state dict with "current" and optionally
            "ground_truth" keys.

    Returns:
        Float score where lower is better.
    """
    current = state.get("current", "")
    if not current:
        return 1000.0

    # TODO: Implement your scoring logic
    # Example: compare against ground truth
    ground_truth = state.get("ground_truth", "")
    if ground_truth:
        # Simple exact match for now
        return 0.0 if current.strip() == ground_truth.strip() else 100.0

    return 50.0  # neutral score


def {name_snake}_ground_truth(state: Dict) -> bool:
    """Evaluate against ground truth.

    Args:
        state: Thought state dict.

    Returns:
        True if the result is correct.
    """
    current = state.get("current", "")
    ground_truth = state.get("ground_truth", "")
    if not current or not ground_truth:
        return False

    # TODO: Implement your ground truth evaluation
    return current.strip().lower() == ground_truth.strip().lower()
'''


def scaffold_use_case(name: str, methods: list) -> None:
    """Generate boilerplate files for a new GoT use case.

    Args:
        name: Use case name in snake_case (e.g., "sentiment_analysis").
        methods: List of reasoning methods to include.
    """
    base_dir = Path(f"examples/{name}")
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "data").mkdir(exist_ok=True)

    name_title = name.replace("_", " ").title()
    class_name = name.replace("_", " ").title().replace(" ", "")

    # __init__.py
    init_path = base_dir / "__init__.py"
    init_path.write_text(f'"""{name_title} example — custom GoT use case."""\n')
    logger.info("Created %s", init_path)

    # Prompter
    prompter_path = base_dir / "prompter.py"
    prompter_path.write_text(
        PROMPTER_TEMPLATE.format(
            name_title=name_title,
            name_display=name.replace("_", " "),
            class_name=class_name,
        )
    )
    logger.info("Created %s", prompter_path)

    # Parser
    parser_path = base_dir / "parser.py"
    parser_path.write_text(
        PARSER_TEMPLATE.format(
            name_title=name_title,
            name_display=name.replace("_", " "),
            class_name=class_name,
        )
    )
    logger.info("Created %s", parser_path)

    # Scoring
    scoring_path = base_dir / "scoring.py"
    scoring_path.write_text(
        SCORING_TEMPLATE.format(
            name_display=name.replace("_", " "),
            name_snake=name,
        )
    )
    logger.info("Created %s", scoring_path)

    logger.info(
        "\nScaffolded use case '%s' in %s/\n"
        "Next steps:\n"
        "  1. Implement prompts in %s/prompter.py\n"
        "  2. Implement parsing in %s/parser.py\n"
        "  3. Implement scoring in %s/scoring.py\n"
        "  4. Add graph topologies in %s/graphs.py\n"
        "  5. Add sample data in %s/data/\n"
        "  6. Run with: python scripts/run_example.py --config your_config.yaml",
        name, base_dir, base_dir, base_dir, base_dir, base_dir, base_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="Use case name in snake_case (e.g., sentiment_analysis)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["io", "cot", "tot", "got"],
        help="Reasoning methods to scaffold (default: io cot tot got)",
    )
    args = parser.parse_args()

    scaffold_use_case(args.name, args.methods)


if __name__ == "__main__":
    main()
