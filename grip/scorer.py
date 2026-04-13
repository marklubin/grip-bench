"""
Scoring and failure classification for GRIP benchmark.

Output is always "true" or "false". Scoring is exact match
after normalization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from grip.engine import EngineSnapshot


@dataclass
class ScoreResult:
    correct: bool
    failure_type: str | None = None   # None if correct
    raw_output: str = ""
    normalized_output: str = ""


def normalize(text: str) -> str:
    """
    Normalize model output to "true", "false", or raw text.

    Handles:
    - Thinking blocks (<think>...</think>)
    - Whitespace/case normalization
    - Common prefixes (Answer:, The answer is, etc.)
    - Stripping quotes and punctuation
    """
    text = text.strip()

    # Remove thinking blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # If multi-line, take the last non-empty line
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        text = lines[-1]

    # Strip common prefixes
    for prefix in [
        "Answer:", "answer:", "The answer is ", "the answer is ",
        "Result:", "result:", "Output:", "output:",
    ]:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()

    # Strip surrounding quotes and trailing punctuation
    text = text.strip("\"'`.!,;")

    # Lowercase and check for true/false
    lower = text.lower().strip()
    if lower == "true":
        return "true"
    if lower == "false":
        return "false"

    # If short text contains true or false, extract it
    if len(lower) < 30:
        if "true" in lower and "false" not in lower:
            return "true"
        if "false" in lower and "true" not in lower:
            return "false"

    return text


def score(
    model_output: str,
    ground_truth: bool,
    engine_history: list[EngineSnapshot] | None = None,
) -> ScoreResult:
    """
    Score a model's output against ground truth.

    Args:
        model_output: raw text from the model
        ground_truth: expected boolean answer
        engine_history: optional engine snapshots (for future regression detection)

    Returns:
        ScoreResult with classification
    """
    norm = normalize(model_output)
    truth_str = "true" if ground_truth else "false"

    result = ScoreResult(
        correct=False,
        raw_output=model_output,
        normalized_output=norm,
    )

    # Exact match
    if norm == truth_str:
        result.correct = True
        return result

    # Wrong answer (opposite)
    if norm in ("true", "false"):
        result.failure_type = "wrong_answer"
        return result

    # Refusal patterns
    refusal_patterns = [
        r"(?i)i can'?t determine",
        r"(?i)i'?m not able to",
        r"(?i)cannot be determined",
        r"(?i)i need (?:to see|more)",
        r"(?i)not enough information",
    ]
    for pattern in refusal_patterns:
        if re.search(pattern, model_output):
            result.failure_type = "refusal"
            return result

    # Can't parse
    result.failure_type = "parse_error"
    return result
