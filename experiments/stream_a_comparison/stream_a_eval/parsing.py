"""Parse Qwen evidence-sufficiency outputs.

Only a JSON object with a label field, or an output that is exactly one
label, is accepted. A label mentioned inside a sentence is invalid. Invalid
outputs are never treated as SUFFICIENT.
"""

from __future__ import annotations

import json
import re

VALID_LABELS = ("SUFFICIENT", "INSUFFICIENT", "UNCERTAIN")
_LABELS = set(VALID_LABELS)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_OBJECT = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_sufficiency_output(text: str | None) -> tuple[str | None, str | None]:
    """Return ``(label, error)``.

    ``label`` is one of SUFFICIENT, INSUFFICIENT, UNCERTAIN, or None.
    ``error`` is None when the output is valid.
    """
    if text is None:
        return None, "empty_output"
    raw = text.strip()
    if not raw:
        return None, "empty_output"

    fenced = _FENCE.findall(raw)
    body = fenced[0].strip() if len(fenced) == 1 else raw
    if len(fenced) > 1:
        return None, "multiple_code_fences"

    objects = _OBJECT.findall(body)
    if len(objects) > 1:
        return None, "multiple_json_objects"
    if len(objects) == 1:
        try:
            payload = json.loads(objects[0])
        except json.JSONDecodeError:
            return None, "invalid_json"
        if not isinstance(payload, dict) or "label" not in payload:
            return None, "missing_label_field"
        label = str(payload["label"]).strip().upper()
        if label not in _LABELS:
            return None, f"invalid_label:{payload['label']}"
        return label, None

    compact = raw.strip().strip("`").strip().upper()
    if compact in _LABELS and "\n" not in raw.strip():
        return compact, None
    return None, "unparseable"
