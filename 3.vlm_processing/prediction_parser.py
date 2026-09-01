# -*- coding: utf-8 -*-
"""
Ki-67 value extraction from raw VLM response text.

Supports multiple response formats, including:
- explicit Ki-67 or proliferation index lines
- escaped LaTeX percentages (e.g. 23.08\\%)
- JSON snippets
- values with or without "%"
- positive, negative and total cell counts
"""

from __future__ import annotations

import json
import re
from typing import Any


class Ki67ParseError(ValueError):
    """Raised when a Ki-67 percentage cannot be extracted from the text."""


_DECIMAL_COMMA_PATTERN = re.compile(r"(?<=\d),(?=\d)")
_INLINE_WHITESPACE_PATTERN = re.compile(r"[ \t\r\f\v]+")
_PERCENT_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*%")
_NUMBER_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)")

_LABEL_PATTERNS = [
    re.compile(
        r"ki\s*[- ]?\s*67(?:\s*(?:index|label(?:l)?ing\s*index|li|score|value|percentage))?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:índice|indice)\s*ki\s*[- ]?\s*67",
        re.IGNORECASE,
    ),
    re.compile(r"proliferation\s+index", re.IGNORECASE),
    re.compile(r"proliferative\s+index", re.IGNORECASE),
    re.compile(r"label(?:l)?ing\s+index", re.IGNORECASE),
    re.compile(r"mib-?1(?:\s+index)?", re.IGNORECASE),
]

_STRONG_CONTEXT_KEYWORDS = (
    "ki67",
    "ki-67",
    "ki 67",
    "ki67 index",
    "ki-67 index",
    "índice ki67",
    "índice ki-67",
    "indice ki67",
    "indice ki-67",
    "proliferation index",
    "proliferative index",
    "labeling index",
    "labelling index",
    "mib-1 index",
)

_MEDIUM_CONTEXT_KEYWORDS = (
    "index",
    "índice",
    "indice",
    "proliferation",
    "proliferative",
    "labeling",
    "labelling",
    "estimated",
    "estimate",
    "resultado",
    "result",
    "valor",
    "value",
    "score",
    "percentage",
    "porcentaje",
)

_COUNT_CONTEXT_KEYWORDS = (
    "positive cells",
    "negative cells",
    "immunopositive",
    "immunonegative",
    "positive nuclei",
    "negative nuclei",
    "total cells",
    "cells counted",
    "tumor cells",
)

_JSON_KEYS = {
    "ki67_index",
    "ki_67_index",
    "ki67",
    "ki_67",
    "ki67_value",
    "ki_67_value",
    "ki67_percent",
    "ki_67_percent",
    "ki67_percentage",
    "ki_67_percentage",
    "proliferation_index",
    "proliferation_percent",
    "proliferation_percentage",
}


def _normalize_text(text: str) -> str:
    normalized = text.strip()
    normalized = normalized.replace("\\\\%", "%").replace("\\%", "%")
    normalized = normalized.replace("％", "%")
    normalized = normalized.replace("–", "-").replace("—", "-").replace("−", "-")
    normalized = normalized.replace("\\(", "(").replace("\\)", ")")
    normalized = normalized.replace("\\[", "[").replace("\\]", "]")
    normalized = normalized.replace("≤", "<=").replace("≥", ">=")

    normalized = re.sub(r"\bper\s+cent\b", "%", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bpercent(?:age)?\b", "%", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bpor\s+ciento\b", "%", normalized, flags=re.IGNORECASE)

    normalized = _DECIMAL_COMMA_PATTERN.sub(".", normalized)
    normalized = _INLINE_WHITESPACE_PATTERN.sub(" ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized


def _to_float_in_range(value: Any) -> float | None:
    if isinstance(value, str):
        value = value.strip().replace("%", "").replace(",", ".")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if 0.0 <= numeric <= 100.0 else None


def _window(text: str, start: int, end: int, radius: int = 80) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return text[left:right].lower()


def _is_ki67_marker_number(text: str, start: int, end: int) -> bool:
    if text[start:end] != "67":
        return False
    marker_window = text[max(0, start - 8):min(len(text), end + 2)].lower()
    return re.search(r"ki\s*[- ]?\s*67\b", marker_window) is not None


def _is_formula_multiplier(text: str, start: int, value: float) -> bool:
    if value != 100.0:
        return False
    left_context = text[max(0, start - 32):start].lower()
    return (
        re.search(r"multiply(?:\s+it)?\s+by\s*$", left_context) is not None
        or "x" in left_context[-4:]
        or "*" in left_context[-4:]
    )


def _score_context(context: str) -> int:
    score = 0
    for kw in _STRONG_CONTEXT_KEYWORDS:
        if kw in context:
            score += 10
    for kw in _MEDIUM_CONTEXT_KEYWORDS:
        if kw in context:
            score += 2
    for kw in _COUNT_CONTEXT_KEYWORDS:
        if kw in context:
            score -= 2
    return score


def _walk_json_for_ki67(obj: Any) -> float | None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_norm = str(key).strip().lower().replace("-", "_").replace(" ", "_")
            if key_norm in _JSON_KEYS:
                numeric = _to_float_in_range(value)
                if numeric is not None:
                    return numeric
            nested = _walk_json_for_ki67(value)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _walk_json_for_ki67(item)
            if nested is not None:
                return nested
    return None


def _extract_from_json(text: str) -> float | None:
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except Exception:
            continue
        value = _walk_json_for_ki67(obj)
        if value is not None:
            return value
    return None


def _extract_from_labeled_segments(text: str) -> float | None:
    """
    Extract from lines or short multi-line segments that explicitly mention
    Ki-67, proliferation index or equivalent labels.
    """
    lines = text.splitlines()
    best_value: float | None = None
    best_score = -10**9
    best_pos = -1

    for i, line in enumerate(lines):
        line_stripped = line.strip()
        if not line_stripped:
            continue

        segment = line_stripped
        if i + 1 < len(lines) and lines[i + 1].strip():
            segment = f"{line_stripped} {lines[i + 1].strip()}"

        for pattern in _LABEL_PATTERNS:
            label_match = pattern.search(segment)
            if not label_match:
                continue

            after_label = segment[label_match.end():label_match.end() + 160]
            context = segment.lower()

            if any(kw in context for kw in _COUNT_CONTEXT_KEYWORDS):
                if not any(
                    kw in context
                    for kw in (
                        "index",
                        "índice",
                        "indice",
                        "value",
                        "score",
                        "resultado",
                        "result",
                        "percentage",
                        "porcentaje",
                    )
                ):
                    continue

            local_best_value: float | None = None
            local_best_score = -10**9
            local_best_pos = 10**9

            for match in _PERCENT_PATTERN.finditer(after_label):
                numeric = _to_float_in_range(match.group(1))
                if numeric is None:
                    continue

                candidate_context = _window(
                    segment,
                    label_match.start(),
                    label_match.end() + match.end(),
                    radius=20,
                )
                score = _score_context(candidate_context)
                distance_penalty = match.start()

                if score > local_best_score or (
                    score == local_best_score and distance_penalty < local_best_pos
                ):
                    local_best_value = numeric
                    local_best_score = score
                    local_best_pos = distance_penalty

            if local_best_value is None:
                for match in re.finditer(r"=\s*([0-9]+(?:\.[0-9]+)?)", after_label):
                    numeric = _to_float_in_range(match.group(1))
                    if numeric is None:
                        continue
                    local_best_value = numeric

            if local_best_value is None:
                for match in _NUMBER_PATTERN.finditer(after_label):
                    absolute_start = label_match.end() + match.start()
                    absolute_end = label_match.end() + match.end()
                    if _is_ki67_marker_number(segment, absolute_start, absolute_end):
                        continue
                    numeric = _to_float_in_range(match.group(1))
                    if numeric is None:
                        continue
                    if _is_formula_multiplier(after_label, match.start(), numeric):
                        continue

                    distance_penalty = match.start()
                    if distance_penalty < local_best_pos:
                        local_best_value = numeric
                        local_best_pos = distance_penalty

            if local_best_value is None:
                continue

            score = _score_context(context)
            pos = text.find(line)

            if score > best_score or (score == best_score and pos > best_pos):
                best_value = local_best_value
                best_score = score
                best_pos = pos

    return best_value


def _extract_contextual_percentage(text: str) -> float | None:
    best_value = None
    best_score = -10**9
    best_pos = -1
    for match in _PERCENT_PATTERN.finditer(text):
        numeric = _to_float_in_range(match.group(1))
        if numeric is None:
            continue
        context = _window(text, match.start(), match.end(), radius=100)
        score = _score_context(context)
        if score <= 0:
            continue
        if score > best_score or (score == best_score and match.start() > best_pos):
            best_value = numeric
            best_score = score
            best_pos = match.start()
    return best_value


def _extract_named_counts(text: str, labels: list[str]) -> list[int]:
    values = []
    for label in labels:
        patterns = [
            rf"\b{label}\b\s*[:=\-]?\s*(\d+)\b",
            rf"\b{label}\b[^0-9\n\r]{{0,20}}(\d+)\b",
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                values.append(int(match.group(1)))
    return values


def _extract_from_counts(text: str) -> float | None:
    positive = _extract_named_counts(
        text,
        [
            r"immunopositive\s+cells?",
            r"positive\s+cells?",
            r"ki\s*[- ]?\s*67\s*positive\s+cells?",
            r"positive\s+tumou?r\s+cells?",
            r"positive\s+nuclei",
            r"positive\s+count",
            r"positive",
        ],
    )
    negative = _extract_named_counts(
        text,
        [
            r"immunonegative\s+cells?",
            r"negative\s+cells?",
            r"ki\s*[- ]?\s*67\s*negative\s+cells?",
            r"negative\s+tumou?r\s+cells?",
            r"negative\s+nuclei",
            r"negative\s+count",
            r"negative",
        ],
    )
    total = _extract_named_counts(
        text,
        [
            r"total\s+cells?",
            r"cells\s+counted",
            r"total\s+nuclei",
            r"overall\s+cells?",
            r"tumou?r\s+cells?\s+counted",
            r"total\s+count",
            r"total",
        ],
    )

    if positive and total:
        pos = positive[-1]
        tot = total[-1]
        if 0 < pos <= tot:
            return round(pos / tot * 100.0, 2)

    if positive and negative:
        pos = positive[-1]
        neg = negative[-1]
        tot = pos + neg
        if tot > 0:
            return round(pos / tot * 100.0, 2)

    return None


def _extract_last_percentage(text: str) -> float | None:
    matches = list(_PERCENT_PATTERN.finditer(text))
    if len(matches) == 1:
        numeric = _to_float_in_range(matches[0].group(1))
        return numeric
    for match in reversed(matches):
        numeric = _to_float_in_range(match.group(1))
        if numeric is not None:
            return numeric
    return None


def _extract_contextual_number(text: str) -> float | None:
    best_value = None
    best_score = -10**9
    best_pos = -1

    for match in _NUMBER_PATTERN.finditer(text):
        if _is_ki67_marker_number(text, match.start(), match.end()):
            continue

        numeric = _to_float_in_range(match.group(1))
        if numeric is None:
            continue

        if _is_formula_multiplier(text, match.start(), numeric):
            continue

        snippet = text[max(0, match.start() - 3):min(len(text), match.end() + 3)].lower()
        if "ki-67" in snippet or "ki67" in snippet or "ki 67" in snippet:
            continue

        context = _window(text, match.start(), match.end(), radius=80)
        score = _score_context(context)

        if score < 10:
            continue

        if any(kw in context for kw in _COUNT_CONTEXT_KEYWORDS):
            if not any(
                k in context
                for k in (
                    "index",
                    "índice",
                    "indice",
                    "value",
                    "score",
                    "resultado",
                    "result",
                    "percentage",
                    "porcentaje",
                )
            ):
                continue

        if score > best_score or (score == best_score and match.start() > best_pos):
            best_value = numeric
            best_score = score
            best_pos = match.start()

    return best_value


def parse_ki67_value(text: str) -> float:
    """Extract a Ki-67 percentage from raw model text.

    Parsing order:
    1. JSON blocks with Ki-67-related keys.
    2. Explicit Ki-67 or proliferation-index labeled segments.
    3. Percentages near Ki-67 or index context.
    4. Reconstruction from positive, negative or total cell counts.
    5. Last valid percentage in the text.
    6. Last valid contextual numeric value.

    Raises
    ------
    Ki67ParseError
        When no valid Ki-67 value can be extracted.
    """
    if not text or not text.strip():
        raise Ki67ParseError(
            "La respuesta del modelo está vacía; "
            "no se puede extraer el valor Ki-67."
        )

    normalized = _normalize_text(text)
    extractors = [
        _extract_from_json,
        _extract_from_labeled_segments,
        _extract_contextual_percentage,
        _extract_from_counts,
        _extract_last_percentage,
        _extract_contextual_number,
    ]

    for extractor in extractors:
        value = extractor(normalized)
        if value is not None:
            return round(value, 2)

    raise Ki67ParseError(
        "No se encontró un valor Ki-67 en la respuesta del modelo. "
        f"Respuesta (primeros 200 caracteres): {text[:200]!r}"
    )

import math
from dataclasses import dataclass

@dataclass(frozen=True)
class Ki67Prediction:
    value: float
    reason: str | None = None
    raw_value: float | None = None


_PREDICTION_DECIMAL_COMMA_PATTERN = re.compile(r"(?<=\d),(?=\d)")
_PREDICTION_SIGNED_PERCENT_PATTERN = re.compile(r"([-+]?[0-9]+(?:\.[0-9]+)?)\s*%")
_PREDICTION_SIGNED_NUMBER_PATTERN = re.compile(r"([-+]?[0-9]+(?:\.[0-9]+)?)")
_PREDICTION_LABEL_PATTERNS = [
    re.compile(
        r"ki\s*[- ]?\s*67(?:\s*(?:index|label(?:l)?ing\s*index|li|score|value|percentage))?",
        re.IGNORECASE,
    ),
    re.compile(r"(?:índice|indice)\s*ki\s*[- ]?\s*67", re.IGNORECASE),
    re.compile(r"proliferation\s+index", re.IGNORECASE),
    re.compile(r"proliferative\s+index", re.IGNORECASE),
    re.compile(r"label(?:l)?ing\s+index", re.IGNORECASE),
    re.compile(r"mib-?1(?:\s+index)?", re.IGNORECASE),
]
_PREDICTION_NON_EVALUABLE_PATTERNS = [
    re.compile(r"\binvalid\s+image\b", re.IGNORECASE),
    re.compile(
        r"\b(?:does\s+not|doesn't|do\s+not|don't)\s+contain\b[^.\n]{0,100}\bevaluable\s+(?:cells?|tissue)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bno\s+evaluable\s+(?:cells?|tissue)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:image|field|sample|specimen)\s+is\s+not\s+evaluable\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bnot\s+an?\s+evaluable\s+(?:image|field|sample|specimen)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\b[^.\n]{0,40}\b(?:cells?|tissue)\b[^.\n]{0,20}\b(?:is|are|were)?\s*evaluable\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:image|field|sample|specimen)\b[^.\n]{0,40}\b(?:cannot|can't|could\s+not)\s+be\s+evaluated\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bunable\s+to\s+evaluate\b", re.IGNORECASE),
]
_PREDICTION_NO_RESULT_PATTERNS = [
    re.compile(
        r"\b(?:(?:unable|not\s+able)\s+to|(?:cannot|can't|could\s+not))\s+"
        r"(?:provide|determine|calculate|estimate|report)\b[^.\n]{0,120}"
        r"\b(?:ki\s*[- ]?\s*67|index|result)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:image|field|sample|specimen)\b[^.\n]{0,80}"
        r"\bdoes\s+not\s+provide\s+enough\s+(?:detail|information)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:calculation|determination|estimation)\s+is\s+not\s+possible\b",
        re.IGNORECASE,
    ),
]
_PREDICTION_JSON_KEYS = {
    "ki67_index",
    "ki_67_index",
    "ki67",
    "ki_67",
    "ki67_value",
    "ki_67_value",
    "ki67_percent",
    "ki_67_percent",
    "ki67_percentage",
    "ki_67_percentage",
    "proliferation_index",
    "proliferation_percent",
    "proliferation_percentage",
}
_PREDICTION_COUNT_CONTEXT_KEYWORDS = (
    "positive cells",
    "negative cells",
    "immunopositive",
    "immunonegative",
    "positive nuclei",
    "negative nuclei",
    "total cells",
    "cells counted",
    "tumor cells",
    "tumour cells",
)
_PREDICTION_INDEX_CONTEXT_KEYWORDS = (
    "index",
    "índice",
    "indice",
    "value",
    "score",
    "result",
    "resultado",
    "percentage",
    "porcentaje",
    "%",
)


def _normalize_prediction_text(text: str) -> str:
    normalized = (text or "").strip()
    normalized = normalized.replace("\\\\%", "%").replace("\\%", "%")
    normalized = normalized.replace("％", "%")
    normalized = normalized.replace("–", "-").replace("—", "-").replace("−", "-")
    normalized = re.sub(r"\bper\s+cent\b", "%", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bpercent(?:age)?\b", "%", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bpor\s+ciento\b", "%", normalized, flags=re.IGNORECASE)
    return _PREDICTION_DECIMAL_COMMA_PATTERN.sub(".", normalized)


def _to_prediction_number(value: Any) -> float | None:
    if isinstance(value, str):
        value = value.strip().replace("%", "").replace(",", ".")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _walk_prediction_json(obj: Any) -> float | None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            normalized_key = str(key).strip().lower().replace("-", "_").replace(" ", "_")
            if normalized_key in _PREDICTION_JSON_KEYS:
                number = _to_prediction_number(value)
                if number is not None:
                    return number
            nested = _walk_prediction_json(value)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _walk_prediction_json(item)
            if nested is not None:
                return nested
    return None


def _extract_prediction_json_value(text: str) -> float | None:
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character not in "{[":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except Exception:
            continue
        number = _walk_prediction_json(value)
        if number is not None:
            return number
    return None


def _extract_prediction_labeled_value(text: str) -> float | None:
    lines = text.splitlines()
    candidates: list[tuple[int, float]] = []
    offset = 0
    for index, line in enumerate(lines):
        segment = line.strip()
        if index + 1 < len(lines) and lines[index + 1].strip():
            segment = f"{segment} {lines[index + 1].strip()}"
        segment_lower = segment.lower()
        for pattern in _PREDICTION_LABEL_PATTERNS:
            for label in pattern.finditer(segment):
                if any(keyword in segment_lower for keyword in _PREDICTION_COUNT_CONTEXT_KEYWORDS):
                    if not any(keyword in segment_lower for keyword in _PREDICTION_INDEX_CONTEXT_KEYWORDS):
                        continue
                after_label = segment[label.end():]
                match = _PREDICTION_SIGNED_PERCENT_PATTERN.search(after_label)
                if match is None:
                    match = re.search(r"=\s*([-+]?[0-9]+(?:\.[0-9]+)?)", after_label)
                if match is None:
                    match = _PREDICTION_SIGNED_NUMBER_PATTERN.search(after_label)
                if match is None:
                    continue
                number = _to_prediction_number(match.group(1))
                if number is not None:
                    candidates.append((offset + label.start(), number))
        offset += len(line) + 1
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _extract_prediction_explicit_value(text: str) -> float | None:
    value = _extract_prediction_json_value(text)
    if value is not None:
        return value
    value = _extract_prediction_labeled_value(text)
    if value is not None:
        return value
    percentages = list(_PREDICTION_SIGNED_PERCENT_PATTERN.finditer(text))
    if percentages:
        return _to_prediction_number(percentages[-1].group(1))
    return None


def extract_predicted_index(text: str) -> Ki67Prediction:
    normalized = _normalize_prediction_text(text)
    if any(pattern.search(normalized) for pattern in _PREDICTION_NON_EVALUABLE_PATTERNS):
        return Ki67Prediction(0.0, "non_evaluable_image", None)
    if any(pattern.search(normalized) for pattern in _PREDICTION_NO_RESULT_PATTERNS):
        return Ki67Prediction(0.0, "value_not_found", None)

    explicit_value = _extract_prediction_explicit_value(normalized)
    if explicit_value is not None and explicit_value < 0.0:
        return Ki67Prediction(0.0, "clamped_below_zero", explicit_value)
    if explicit_value is not None and explicit_value > 100.0:
        return Ki67Prediction(100.0, "clamped_above_100", explicit_value)

    try:
        value = parse_ki67_value(text)
    except Ki67ParseError:
        return Ki67Prediction(0.0, "value_not_found", None)

    return Ki67Prediction(round(value, 2), None, value)


def format_prediction_log(image: str, prediction: Ki67Prediction) -> str | None:
    if prediction.reason is None:
        return None
    raw_value = "NA" if prediction.raw_value is None else f"{prediction.raw_value:.2f}"
    return (
        f"image:{image}, reason:{prediction.reason}, "
        f"raw_value:{raw_value}, stored_value:{prediction.value:.2f}"
    )
