"""
Summarization Prompter — concrete Prompter for text summarization.

Demonstrates how to implement all 5 abstract methods of the GoT Prompter
ABC for a text summarization use case. This serves as a reference for
integrating your own problem domain.
"""

from typing import Any, Dict, List

from src.prompters.base_prompter import BaseCustomPrompter


class SummarizationPrompter(BaseCustomPrompter):
    """Prompter for multi-paragraph text summarization.

    Generates prompts that instruct the LLM to summarize text, merge
    partial summaries, improve summaries, and evaluate quality.

    The prompt design follows these principles:
        - Clear task description with output format instructions
        - Few-shot examples where helpful
        - XML-style tags for structured output extraction
    """

    def __init__(self) -> None:
        super().__init__(few_shot_examples=[])

    def generate_prompt(self, num_branches: int, **kwargs: Any) -> str:
        """Generate a summarization prompt.

        Handles two phases:
            - "decompose": Split the text into sub-sections for parallel
              processing (used by GoT's initial Generate).
            - "summarize" (default): Summarize the given text passage.

        Args:
            num_branches: Number of candidate summaries to request.
            **kwargs: Unpacked thought state. Expected keys:
                - original: Full original text.
                - current: Current text to process.
                - method: Reasoning approach name.
                - phase: Optional phase indicator.

        Returns:
            Prompt string for the LLM.
        """
        method = kwargs.get("method", "io")
        phase = kwargs.get("phase", "summarize")
        current = kwargs.get("current", "")
        original = kwargs.get("original", "")

        if phase == "decompose":
            return (
                "You are given a text passage. Split it into logical sub-sections "
                "that can be summarized independently, then summarize each section.\n\n"
                f"Text:\n{original}\n\n"
                "For each sub-section, produce a partial summary. Format your "
                "response as:\n"
                "<Part 1>\nSummary of section 1\n</Part 1>\n"
                "<Part 2>\nSummary of section 2\n</Part 2>\n\n"
                "Create exactly 2 sub-section summaries."
            )

        text_to_summarize = current if current else original

        if method == "cot":
            return (
                "Summarize the following text step by step.\n\n"
                "Step 1: Identify the main topic and key facts.\n"
                "Step 2: Note important details and relationships.\n"
                "Step 3: Compose a concise summary.\n\n"
                f"Text:\n{text_to_summarize}\n\n"
                "Provide your step-by-step reasoning, then enclose "
                "your final summary in <Summary> tags.\n"
                "<Summary>your summary here</Summary>"
            )

        # Default (IO, ToT, GoT sub-problem)
        prefix = ""
        if num_branches > 1:
            prefix = (
                f"Generate {num_branches} different candidate summaries. "
                "Separate each with ---\n\n"
            )

        return (
            f"{prefix}"
            "Summarize the following text in 2-3 sentences. Capture the "
            "main points and key details. Be concise but complete.\n\n"
            f"Text:\n{text_to_summarize}\n\n"
            "Enclose your summary in <Summary> tags.\n"
            "<Summary>your summary here</Summary>"
        )

    def aggregation_prompt(self, state_dicts: List[Dict], **kwargs: Any) -> str:
        """Generate a prompt for merging partial summaries.

        Used by the Aggregate operation to combine summaries from
        parallel branches into a single coherent summary.

        Args:
            state_dicts: List of thought states, each with a "current"
                key containing a partial summary.
            **kwargs: Additional parameters.

        Returns:
            Prompt string for aggregation.
        """
        partial_summaries = []
        for i, state in enumerate(state_dicts, 1):
            summary = state.get("current", "")
            partial_summaries.append(f"Summary {i}: {summary}")

        summaries_text = "\n\n".join(partial_summaries)

        return (
            "You are given multiple partial summaries of different sections "
            "of the same text. Merge them into a single, coherent summary "
            "that covers all key points without redundancy.\n\n"
            f"{summaries_text}\n\n"
            "Produce a unified summary in 2-3 sentences. Enclose it in "
            "<Summary> tags.\n"
            "<Summary>your merged summary here</Summary>"
        )

    def improve_prompt(self, **kwargs: Any) -> str:
        """Generate a prompt for improving a summary.

        Used by Improve and ValidateAndImprove operations when a
        summary needs refinement.

        Args:
            **kwargs: Unpacked thought state. Expected keys:
                - original: Full original text.
                - current: Current summary to improve.

        Returns:
            Prompt string for improvement.
        """
        original = kwargs.get("original", "")
        current = kwargs.get("current", "")

        return (
            "The following summary needs improvement. It may be missing "
            "key information, contain inaccuracies, or be poorly worded.\n\n"
            f"Original text:\n{original}\n\n"
            f"Current summary:\n{current}\n\n"
            "Provide an improved summary that is more accurate and complete "
            "while remaining concise (2-3 sentences). Enclose it in "
            "<Summary> tags.\n"
            "<Summary>your improved summary here</Summary>"
        )

    def validation_prompt(self, **kwargs: Any) -> str:
        """Generate a prompt for validating a summary.

        Used by ValidateAndImprove to check if a summary is acceptable.

        Args:
            **kwargs: Unpacked thought state. Expected keys:
                - original: Full original text.
                - current: Summary to validate.

        Returns:
            Prompt string for validation.
        """
        original = kwargs.get("original", "")
        current = kwargs.get("current", "")

        return (
            "Evaluate whether the following summary accurately and "
            "completely captures the main points of the original text.\n\n"
            f"Original text:\n{original}\n\n"
            f"Summary:\n{current}\n\n"
            "Respond with <Valid>true</Valid> if the summary is acceptable, "
            "or <Valid>false</Valid> if it needs improvement."
        )

    def score_prompt(self, state_dicts: List[Dict], **kwargs: Any) -> str:
        """Generate a prompt for LLM-based summary scoring.

        Only used when no local scoring function is provided to the
        Score operation.

        Args:
            state_dicts: List of thought states to score.
            **kwargs: Additional parameters.

        Returns:
            Prompt string for scoring.
        """
        entries = []
        for i, state in enumerate(state_dicts, 1):
            original = state.get("original", "")
            current = state.get("current", "")
            entries.append(
                f"Text {i}:\n{original}\n\nSummary {i}:\n{current}"
            )

        all_entries = "\n\n---\n\n".join(entries)

        return (
            "Rate each summary on a scale of 1-10 for accuracy, "
            "completeness, and conciseness.\n\n"
            f"{all_entries}\n\n"
            "For each summary, provide a score. Format:\n"
            "<Score 1>number</Score 1>\n"
            "<Score 2>number</Score 2>\n"
            "... and so on."
        )
