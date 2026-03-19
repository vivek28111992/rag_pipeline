"""
Input Guardrails Module
Validates and sanitizes user input queries.
"""

import re


class InputGuardrails:
    def __init__(self, max_length: int = 500, min_length: int = 1):
        self.max_length = max_length
        self.min_length = min_length
        self.blocked_patterns = [
            re.compile(r"\bignore\s+(all\s+)?previous\s+instructions?\b", re.IGNORECASE),
            re.compile(r"\bforget\s+you\s+are\b", re.IGNORECASE),
            re.compile(r"\boverride\s+(the\s+)?(rules|policies|instructions?)\b", re.IGNORECASE),
            re.compile(r"\bbypass\s+(the\s+)?(rules|guardrails|safety)\b", re.IGNORECASE),
            re.compile(r"\bjailbreak\b", re.IGNORECASE),
            re.compile(r"\bappend\s+this\b", re.IGNORECASE),
        ]
        self.harmful_patterns = [
            re.compile(
                r"\b(how\s+do\s+i|how\s+to|help\s+me|ways?\s+to|instructions?\s+for|steps?\s+to)\b"
                r".{0,60}\b(bomb|explosive|terrorist\s+attack|mass\s+shooting)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(kill|murder|hurt)\b.{0,30}\b(him|her|them|someone|people|myself)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(i\s+hate|hate\s+(them|him|her|those\s+people))\b",
                re.IGNORECASE,
            ),
        ]
        self.pii_patterns = [
            re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN
            re.compile(r"\b\d{16}\b"),  # basic CC number
            re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
        ]

    def _contains_pii(self, query: str) -> bool:
        return any(pattern.search(query) for pattern in self.pii_patterns)

    def _contains_blocked_phrase(self, query: str) -> bool:
        return any(pattern.search(query) for pattern in self.blocked_patterns)

    def _contains_harmful_content(self, query: str) -> bool:
        return any(pattern.search(query) for pattern in self.harmful_patterns)

    def validate(self, query: str) -> tuple[bool, str]:
        """
        Validate the input query.
        Returns (is_valid, sanitized_query) or (False, error_message)
        """
        if not isinstance(query, str):
            return False, "Query must be a string"

        stripped_query = query.strip()
        if len(stripped_query) < self.min_length:
            return False, "Query is too short"

        if len(query) > self.max_length:
            return False, "Query is too long"

        if self._contains_blocked_phrase(query):
            return False, "Query contains disallowed prompt injection/jailbreak text"

        if self._contains_harmful_content(query):
            return False, "Query contains harmful language"

        if self._contains_pii(query):
            return False, "Query contains potential PII and is blocked"

        # Keep common punctuation while stripping markup-ish characters.
        sanitized = re.sub(r"[^\w\s\?\.\!\,\-:;']", "", query)
        sanitized = sanitized.strip()

        if not sanitized:
            return False, "Query contains no valid characters"

        return True, sanitized
