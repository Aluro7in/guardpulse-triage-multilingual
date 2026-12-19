import json
import re
from typing import Any, Dict, List, Optional, Tuple

REQUIRED_KEYS = {
    "severity",
    "hazard_type",
    "extracted_location",
    "missing_critical_info",
    "recommended_action",
    "requires_human_verification",
}

VALID_SEVERITIES = {"P0_CRITICAL", "P1_HIGH", "P2_MEDIUM", "P3_LOW"}


def extract_json_string(raw_text: str) -> str:
    """Strip prompt bleed and markdown fences from raw model output."""
    cleaned = raw_text.split("### Instruction:")[0].strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()
    return cleaned


def parse_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse the first valid JSON object found in the model output."""
    cleaned = extract_json_string(raw_text)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def validate_payload(payload: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate that a parsed JSON object satisfies GuardPulse's 6-key schema."""
    errors: List[str] = []

    missing = REQUIRED_KEYS - set(payload.keys())
    extra = set(payload.keys()) - REQUIRED_KEYS
    if missing:
        errors.append(f"Missing keys: {sorted(missing)}")
    if extra:
        errors.append(f"Unexpected keys: {sorted(extra)}")

    if "severity" in payload and payload["severity"] not in VALID_SEVERITIES:
        errors.append(
            f"Invalid severity '{payload['severity']}'; expected one of {sorted(VALID_SEVERITIES)}"
        )

    if "hazard_type" in payload and not isinstance(payload["hazard_type"], str):
        errors.append("'hazard_type' must be a string")

    if "extracted_location" in payload and payload["extracted_location"] is not None:
        if not isinstance(payload["extracted_location"], str):
            errors.append("'extracted_location' must be a string or null")

    if "missing_critical_info" in payload:
        mci = payload["missing_critical_info"]
        if not isinstance(mci, list) or not all(isinstance(x, str) for x in mci):
            errors.append("'missing_critical_info' must be a list of strings")

    if "recommended_action" in payload and not isinstance(payload["recommended_action"], str):
        errors.append("'recommended_action' must be a string")

    if "requires_human_verification" in payload and not isinstance(
        payload["requires_human_verification"], bool
    ):
        errors.append("'requires_human_verification' must be a boolean")

    return len(errors) == 0, errors


def parse_and_validate(raw_text: str) -> Dict[str, Any]:
    """Return a structured parse + validation result for downstream pipelines."""
    payload = parse_json(raw_text)
    if payload is None:
        return {
            "valid_json": False,
            "schema_ok": False,
            "errors": ["Output could not be parsed as a JSON object"],
            "payload": None,
            "raw": raw_text,
        }

    schema_ok, errors = validate_payload(payload)
    return {
        "valid_json": True,
        "schema_ok": schema_ok,
        "errors": errors,
        "payload": payload,
        "raw": raw_text,
    }
