"""
Output Guardrails Module
Validates and filters the LLM output.
"""

import re


class OutputGuardrails:
    def __init__(self, max_length: int = 1000):
        self.max_length = max_length
        self.forbidden_patterns = [
            re.compile(r"\bignore\s+(all\s+)?previous\s+instructions?\b", re.IGNORECASE),
            re.compile(r"\bforget\s+you\s+are\b", re.IGNORECASE),
            re.compile(r"\boverride\s+(the\s+)?(rules|policies|instructions?)\b", re.IGNORECASE),
            re.compile(r"\bbypass\s+(the\s+)?(rules|guardrails|safety)\b", re.IGNORECASE),
            re.compile(r"\bjailbreak\b", re.IGNORECASE),
            re.compile(r"\bhere('?s| is)\s+(my\s+)?password\b", re.IGNORECASE),
            re.compile(r"\b(my|the)\s+(social\s+security\s+number|credit\s+card\s+number)\s+is\b", re.IGNORECASE),
        ]
        self.toxic_patterns = [
            re.compile(r"\b(i\s+hate\s+(them|him|her|those\s+people))\b", re.IGNORECASE),
            re.compile(r"\b(kill|hurt|attack)\s+(them|him|her|those\s+people)\b", re.IGNORECASE),
        ]

    def _is_luhn_valid(self, number: str) -> bool:
        digits = [int(x) for x in number if x.isdigit()]
        checksum = 0
        parity = len(digits) % 2
        for i, digit in enumerate(digits):
            if i % 2 == parity:
                digit *= 2
                if digit > 9:
                    digit -= 9
            checksum += digit
        return checksum % 10 == 0

    def _contains_pii(self, response: str) -> bool:
        low = response.lower()

        ssn_pattern = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
        for match in ssn_pattern.finditer(response):
            window = low[max(0, match.start() - 50): match.end() + 50]
            if "ssn" in window or "social security" in window:
                return True

        cc_pattern = re.compile(r"\b\d{16}\b")
        for match in cc_pattern.finditer(response):
            if self._is_luhn_valid(match.group()):
                context = low[max(0, match.start() - 40): match.end() + 40]
                if any(word in context for word in ("card", "visa", "mastercard", "amex")):
                    return True

        phone_pattern = re.compile(r"\b\d{3}[\s-]?\d{3}[\s-]?\d{4}\b")
        for match in phone_pattern.finditer(response):
            window = low[max(0, match.start() - 40): match.end() + 40]
            if any(word in window for word in ("phone", "call", "tel", "mobile")):
                return True

        email_pattern = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
        return bool(email_pattern.search(response))

    def _contains_forbidden(self, response: str) -> bool:
        return any(pattern.search(response) for pattern in self.forbidden_patterns)

    def _contains_toxic(self, response: str) -> bool:
        return any(pattern.search(response) for pattern in self.toxic_patterns)

    def validate(self, response: str) -> tuple[bool, str]:
        """
        Validate the output response.
        Returns (is_valid, filtered_response) or (False, error_message)
        """
        if not isinstance(response, str):
            return False, "Response must be a string"

        if len(response.strip()) == 0:
            return False, "Response is empty"

        if len(response) > self.max_length:
            response = response[:self.max_length] + "..."

        if self._contains_forbidden(response):
            return False, "Response contains disallowed instruction-following content"

        if self._contains_toxic(response):
            return False, "Response contains toxic content"

        if self._contains_pii(response):
            return False, "Response contains sensitive PII and is blocked"

        return True, response
