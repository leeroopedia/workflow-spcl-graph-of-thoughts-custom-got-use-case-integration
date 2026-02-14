"""
Base custom Parser with extraction utilities.

Extends the GoT Parser ABC with convenience methods for extracting
structured content from LLM responses using XML tags, JSON blocks,
and regex patterns. Subclass this for your specific problem domain.
"""

import json
import logging
import re
from abc import abstractmethod
from typing import Any, Dict, List, Optional, Union

from graph_of_thoughts.parser import Parser

logger = logging.getLogger(__name__)


class BaseCustomParser(Parser):
    """Extended Parser base with response extraction utilities.

    Subclasses must implement all five abstract methods from the GoT
    Parser ABC. This class adds helpers for extracting tagged content,
    JSON blocks, and numeric values from LLM responses.

    Example:
        >>> class MyParser(BaseCustomParser):
        ...     def parse_generate_answer(self, state, texts):
        ...         results = []
        ...         for text in texts:
        ...             answer = self._extract_tag(text, "Answer")
        ...             new_state = {**state, "current": answer or text.strip()}
        ...             results.append(new_state)
        ...         return results
    """

    @staticmethod
    def _extract_tag(text: str, tag: str) -> Optional[str]:
        """Extract content from XML-style tags in LLM response.

        Args:
            text: Raw LLM response text.
            tag: Tag name to extract (e.g., "Answer" for <Answer>...</Answer>).

        Returns:
            Extracted content string, or None if tag not found.
        """
        pattern = rf"<{tag}>(.*?)</{tag}>"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    @staticmethod
    def _extract_json(text: str) -> Optional[Any]:
        """Extract and parse a JSON block from LLM response.

        Looks for content between ```json ... ``` fences first,
        then falls back to finding any {...} or [...] block.

        Args:
            text: Raw LLM response text.

        Returns:
            Parsed JSON object, or None if extraction fails.
        """
        # Try fenced JSON block
        fenced = re.search(r"```json\s*(.*?)```", text, re.DOTALL)
        if fenced:
            try:
                return json.loads(fenced.group(1).strip())
            except json.JSONDecodeError:
                pass

        # Try raw JSON object or array
        for pattern in [r"\{.*\}", r"\[.*\]"]:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    continue

        return None

    @staticmethod
    def _extract_number(text: str) -> Optional[float]:
        """Extract a numeric value from LLM response.

        Looks for the first standalone number (int or float) in the text.

        Args:
            text: Raw LLM response text.

        Returns:
            Extracted float value, or None if not found.
        """
        match = re.search(r"[-+]?\d*\.?\d+", text)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                return None
        return None

    @abstractmethod
    def parse_generate_answer(
        self, state: Dict, texts: List[str]
    ) -> List[Dict]:
        """Parse LLM responses from a Generate operation.

        Args:
            state: The input thought state dict.
            texts: List of LLM response strings.

        Returns:
            List of new thought state dicts (one per parsed response).
        """

    @abstractmethod
    def parse_aggregation_answer(
        self, states: List[Dict], texts: List[str]
    ) -> Union[Dict, List[Dict]]:
        """Parse LLM responses from an Aggregate operation.

        Args:
            states: List of thought state dicts being aggregated.
            texts: List of LLM response strings.

        Returns:
            Single merged state dict, or list of merged state dicts.
        """

    @abstractmethod
    def parse_improve_answer(
        self, state: Dict, texts: List[str]
    ) -> Dict:
        """Parse LLM responses from an Improve operation.

        Args:
            state: The thought state dict being improved.
            texts: List of LLM response strings.

        Returns:
            Updated thought state dict.
        """

    @abstractmethod
    def parse_validation_answer(
        self, state: Dict, texts: List[str]
    ) -> bool:
        """Parse LLM responses from a validation check.

        Args:
            state: The thought state dict being validated.
            texts: List of LLM response strings.

        Returns:
            True if the response indicates validity, False otherwise.
        """

    @abstractmethod
    def parse_score_answer(
        self, states: List[Dict], texts: List[str]
    ) -> List[float]:
        """Parse LLM responses from a Score operation.

        Args:
            states: List of thought state dicts being scored.
            texts: List of LLM response strings.

        Returns:
            List of float scores corresponding to each state.
        """
