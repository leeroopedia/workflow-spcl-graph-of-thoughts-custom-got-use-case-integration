"""
Base custom Prompter with helper utilities.

Extends the GoT Prompter ABC with convenience methods for building
prompt strings that include few-shot examples and structured output
instructions. Subclass this for your specific problem domain.
"""

from abc import abstractmethod
from typing import Any, Dict, List, Optional

from graph_of_thoughts.prompter import Prompter


class BaseCustomPrompter(Prompter):
    """Extended Prompter base with prompt-building utilities.

    Subclasses must implement all five abstract methods from the GoT
    Prompter ABC. This class adds helpers for formatting few-shot
    examples and output instructions that are common across domains.

    Example:
        >>> class MyPrompter(BaseCustomPrompter):
        ...     def generate_prompt(self, num_branches, **kwargs):
        ...         examples = self._format_examples(self.few_shot_examples)
        ...         return f"Task: ...\\n{examples}\\nInput: {kwargs['current']}"
    """

    def __init__(self, few_shot_examples: Optional[List[Dict[str, str]]] = None) -> None:
        """Initialize the prompter.

        Args:
            few_shot_examples: Optional list of {"input": ..., "output": ...}
                dicts used as in-context examples in prompts.
        """
        self.few_shot_examples = few_shot_examples or []

    def _format_examples(self, examples: Optional[List[Dict[str, str]]] = None) -> str:
        """Format few-shot examples into a prompt string block.

        Args:
            examples: List of example dicts with "input" and "output" keys.
                Falls back to self.few_shot_examples if None.

        Returns:
            Formatted string block with numbered examples.
        """
        exs = examples if examples is not None else self.few_shot_examples
        if not exs:
            return ""
        lines = []
        for i, ex in enumerate(exs, 1):
            lines.append(f"Example {i}:")
            lines.append(f"  Input: {ex['input']}")
            lines.append(f"  Output: {ex['output']}")
        return "\n".join(lines)

    def _wrap_output_instruction(self, instruction: str, tag: str = "Answer") -> str:
        """Wrap an output instruction with XML-style tags.

        Args:
            instruction: The core instruction text.
            tag: XML tag name to wrap the expected output area.

        Returns:
            Instruction string with output tags.
        """
        return (
            f"{instruction}\n\n"
            f"Enclose your answer in <{tag}> tags, e.g.:\n"
            f"<{tag}>your answer here</{tag}>"
        )

    @abstractmethod
    def generate_prompt(self, num_branches: int, **kwargs: Any) -> str:
        """Generate the main task prompt.

        Called by the Generate operation. Receives unpacked thought state
        as kwargs plus the number of branches to generate.

        Args:
            num_branches: Number of distinct solutions to request.
            **kwargs: Unpacked thought state dict fields.

        Returns:
            Prompt string for the language model.
        """

    @abstractmethod
    def aggregation_prompt(self, state_dicts: List[Dict], **kwargs: Any) -> str:
        """Generate a prompt for merging multiple intermediate results.

        Called by the Aggregate operation when combining results from
        parallel branches.

        Args:
            state_dicts: List of thought state dicts to merge.
            **kwargs: Additional parameters.

        Returns:
            Prompt string for aggregation.
        """

    @abstractmethod
    def improve_prompt(self, **kwargs: Any) -> str:
        """Generate a prompt for improving a suboptimal result.

        Called by Improve and ValidateAndImprove operations.

        Args:
            **kwargs: Unpacked thought state dict fields.

        Returns:
            Prompt string for improvement.
        """

    @abstractmethod
    def validation_prompt(self, **kwargs: Any) -> str:
        """Generate a prompt for validating a result.

        Called by ValidateAndImprove when checking result correctness.

        Args:
            **kwargs: Unpacked thought state dict fields.

        Returns:
            Prompt string for validation.
        """

    @abstractmethod
    def score_prompt(self, state_dicts: List[Dict], **kwargs: Any) -> str:
        """Generate a prompt for LLM-based quality scoring.

        Called by the Score operation when no local scoring_function is
        provided. Not needed if you use programmatic scoring.

        Args:
            state_dicts: List of thought state dicts to score.
            **kwargs: Additional parameters.

        Returns:
            Prompt string for scoring.
        """
