"""
Scoring and failure classification for GRIP benchmark.

Mechanical scoring: exact match against ground truth, verified by
running actual Python. Failure classification via version history matching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from grip.program import Snapshot


@dataclass
class ScoreResult:
    correct: bool
    failure_type: str | None = None   # None if correct
    regression_distance: int | None = None  # for state_regression
    regression_tier: int | None = None       # tier of the matched version
    matched_step: int | None = None          # which historical step matched
    raw_output: str = ""
    normalized_output: str = ""


def normalize(text: str) -> str:
    """
    Normalize model output for comparison.

    Handles:
    - Whitespace stripping
    - Removing quotes around values
    - Stripping common prefixes ("Output:", "Result:", ">>>", etc.)
    - Extracting the last line (models sometimes add explanation)
    """
    text = text.strip()

    # Remove thinking blocks (Qwen /think mode)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # If multi-line, take the last non-empty line (output is usually last)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        text = lines[-1]

    # Strip common prefixes
    for prefix in ["Output:", "Result:", ">>>", "output:", "result:", "Answer:", "answer:",
                    "The answer is ", "The output is ", "the answer is ", "the output is ",
                    "So the output is ", "So the answer is "]:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            # Remove trailing period after extraction
            text = text.rstrip(".")

    # Strip surrounding quotes
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1]

    # If text is still long (probably thinking/explanation), try to find
    # a standalone value: look for common patterns like "= 10" or "is 10"
    if len(text) > 50:
        # Try "the answer/output/result is X" pattern anywhere
        m = re.search(r"(?:answer|output|result)\s+is\s+(.+?)(?:\.|$)", text, re.IGNORECASE)
        if m:
            text = m.group(1).strip()
        else:
            # Try to find the last "= VALUE" pattern
            m = re.search(r"=\s*([^\s=]+)\s*$", text)
            if m:
                text = m.group(1).strip().rstrip(".")

    return text.strip()


def score(
    model_output: str,
    ground_truth: str,
    version_history: list[Snapshot],
) -> ScoreResult:
    """
    Score a model's output against ground truth and version history.

    Args:
        model_output: raw text from the model
        ground_truth: expected output (from exec)
        version_history: snapshots with output_for_query filled

    Returns:
        ScoreResult with classification
    """
    norm_output = normalize(model_output)
    norm_truth = normalize(ground_truth)

    result = ScoreResult(
        correct=False,
        raw_output=model_output,
        normalized_output=norm_output,
    )

    # 1. Exact match
    if norm_output == norm_truth:
        result.correct = True
        return result

    # 2. Check for refusal
    refusal_patterns = [
        r"(?i)i can'?t determine",
        r"(?i)i'?m not able to",
        r"(?i)i don'?t have enough",
        r"(?i)cannot be determined",
        r"(?i)i need (?:to see|more)",
        r"(?i)without (?:running|executing)",
    ]
    for pattern in refusal_patterns:
        if re.search(pattern, model_output):
            result.failure_type = "refusal"
            return result

    # 3. Match against version history (reverse order = most recent first)
    # Skip the final version (index 0 in reversed) since it matches ground
    # truth and was already checked above.
    for i, snap in enumerate(reversed(version_history)):
        if snap.output_for_query is None:
            continue
        norm_snap = normalize(snap.output_for_query)
        if norm_snap == norm_truth:
            continue  # same as ground truth, not informative
        if norm_output == norm_snap:
            distance = i  # 1 = missed last op, 2 = missed last 2, etc.

            # Classify by distance
            if distance == 1:
                result.failure_type = "recency_miss"
            else:
                result.failure_type = "state_regression"

            result.regression_distance = distance
            result.regression_tier = snap.tier
            result.matched_step = snap.step
            return result

    # 4. No match at all
    result.failure_type = "hallucination"
    return result


def score_checkpoints(
    model_outputs: list[str],
    checkpoints: list,
    version_history: list[Snapshot],
) -> list[ScoreResult]:
    """
    Score multiple eval checkpoint outputs.

    Args:
        model_outputs: one output per checkpoint
        checkpoints: EvalCheckpoint objects
        version_history: full version history

    Returns:
        list of ScoreResult, one per checkpoint
    """
    results = []
    for output, checkpoint in zip(model_outputs, checkpoints):
        result = score(output, checkpoint.expected, version_history)
        results.append(result)
    return results
