"""
Summarization Parser — concrete Parser for text summarization.

Demonstrates how to implement all 5 abstract methods of the GoT Parser
ABC for a text summarization use case. This serves as a reference for
integrating your own problem domain.
"""

import logging
import re
from typing import Any, Dict, List, Union

from src.parsers.base_parser import BaseCustomParser

logger = logging.getLogger(__name__)


class SummarizationParser(BaseCustomParser):
    """Parser for text summarization LLM responses.

    Extracts structured data from LLM responses using XML-style tags
    and regex patterns. Handles malformed responses gracefully with
    fallback behavior.
    """

    def parse_generate_answer(
        self, state: Dict, texts: List[str]
    ) -> List[Dict]:
        """Parse responses from a Generate operation.

        Handles two phases:
            - "decompose": Extracts <Part N> tagged sub-sections, creating
              separate thought states for each.
            - "summarize" (default): Extracts <Summary> tagged content.

        Args:
            state: Input thought state dict.
            texts: List of LLM response strings.

        Returns:
            List of new thought state dicts.
        """
        phase = state.get("phase", "summarize")

        if phase == "decompose":
            return self._parse_decompose(state, texts)

        results = []
        for text in texts:
            # Handle multiple candidates separated by ---
            candidates = text.split("---")
            for candidate in candidates:
                candidate = candidate.strip()
                if not candidate:
                    continue

                summary = self._extract_tag(candidate, "Summary")
                if summary is None:
                    # Fallback: use the entire response
                    summary = candidate

                new_state = {**state}
                new_state["current"] = summary
                new_state["phase"] = "summarize"
                results.append(new_state)

        if not results:
            # Fallback: return state with raw first response
            new_state = {**state}
            new_state["current"] = texts[0] if texts else state.get("current", "")
            results.append(new_state)

        return results

    def _parse_decompose(
        self, state: Dict, texts: List[str]
    ) -> List[Dict]:
        """Parse decomposition responses into separate part states.

        Args:
            state: Input thought state dict.
            texts: List of LLM response strings.

        Returns:
            List of thought states, one per extracted sub-section.
        """
        results = []
        for text in texts:
            # Extract <Part N>...</Part N> sections
            parts = re.findall(
                r"<Part\s*(\d+)>(.*?)</Part\s*\d+>", text, re.DOTALL
            )

            if parts:
                for part_num, content in parts:
                    new_state = {**state}
                    new_state["current"] = content.strip()
                    new_state["part"] = f"Part {part_num}"
                    new_state["phase"] = "summarize"
                    results.append(new_state)
            else:
                # Fallback: split text roughly in half by sentences
                sentences = text.replace("\n", " ").split(". ")
                mid = len(sentences) // 2
                part1 = ". ".join(sentences[:mid]).strip()
                part2 = ". ".join(sentences[mid:]).strip()

                for i, part_text in enumerate([part1, part2], 1):
                    new_state = {**state}
                    new_state["current"] = part_text
                    new_state["part"] = f"Part {i}"
                    new_state["phase"] = "summarize"
                    results.append(new_state)

        return results if results else [{**state, "phase": "summarize"}]

    def parse_aggregation_answer(
        self, states: List[Dict], texts: List[str]
    ) -> Union[Dict, List[Dict]]:
        """Parse responses from an Aggregate operation.

        Args:
            states: List of thought states being aggregated.
            texts: List of LLM response strings.

        Returns:
            Merged thought state dict.
        """
        base_state = {**states[0]} if states else {}

        for text in texts:
            summary = self._extract_tag(text, "Summary")
            if summary:
                base_state["current"] = summary
                base_state.pop("part", None)
                return base_state

        # Fallback: concatenate current states
        merged = " ".join(s.get("current", "") for s in states)
        base_state["current"] = merged
        base_state.pop("part", None)
        return base_state

    def parse_improve_answer(
        self, state: Dict, texts: List[str]
    ) -> Dict:
        """Parse responses from an Improve operation.

        Args:
            state: Thought state being improved.
            texts: List of LLM response strings.

        Returns:
            Updated thought state dict.
        """
        new_state = {**state}
        for text in texts:
            summary = self._extract_tag(text, "Summary")
            if summary:
                new_state["current"] = summary
                return new_state

        # Fallback: use raw response
        if texts:
            new_state["current"] = texts[0].strip()
        return new_state

    def parse_validation_answer(
        self, state: Dict, texts: List[str]
    ) -> bool:
        """Parse responses from a validation check.

        Args:
            state: Thought state being validated.
            texts: List of LLM response strings.

        Returns:
            True if the summary is deemed valid.
        """
        for text in texts:
            valid_str = self._extract_tag(text, "Valid")
            if valid_str is not None:
                return valid_str.lower().strip() in ("true", "yes", "1")

            # Fallback: look for true/false keywords
            text_lower = text.lower()
            if "true" in text_lower or "acceptable" in text_lower:
                return True
            if "false" in text_lower or "needs improvement" in text_lower:
                return False

        return True  # Default to valid if parsing fails

    def parse_score_answer(
        self, states: List[Dict], texts: List[str]
    ) -> List[float]:
        """Parse responses from a Score operation.

        Args:
            states: List of thought states being scored.
            texts: List of LLM response strings.

        Returns:
            List of float scores, one per state.
        """
        scores = []
        for text in texts:
            # Try to extract <Score N> tags
            score_matches = re.findall(
                r"<Score\s*\d+>(.*?)</Score\s*\d+>", text, re.DOTALL
            )
            for match in score_matches:
                val = self._extract_number(match)
                if val is not None:
                    scores.append(val)

        # If we got enough scores, return them
        if len(scores) >= len(states):
            return scores[: len(states)]

        # Fallback: try to extract any numbers from the full text
        for text in texts:
            numbers = re.findall(r"\b(\d+(?:\.\d+)?)\b", text)
            for n in numbers:
                try:
                    scores.append(float(n))
                except ValueError:
                    continue

        # Pad or trim to match states
        while len(scores) < len(states):
            scores.append(5.0)  # neutral score
        return scores[: len(states)]
