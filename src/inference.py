import argparse
import json
import re
from typing import Any, Dict, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

BASE_MODEL = "google/gemma-3-4b-pt"
DEFAULT_ADAPTER = "Moi7/adaption_emergency_threat_triage"

REQUIRED_KEYS = {
    "severity",
    "hazard_type",
    "extracted_location",
    "missing_critical_info",
    "recommended_action",
    "requires_human_verification",
}
VALID_SEVERITIES = {"P0_CRITICAL", "P1_HIGH", "P2_MEDIUM", "P3_LOW"}


def load_guardpulse(base_model: str = BASE_MODEL, adapter_id: str = DEFAULT_ADAPTER):
    """Load the Gemma 3 4B base model and merge the GuardPulse LoRA adapter."""
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype="auto",
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, adapter_id).merge_and_unload()
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    return pipeline("text-generation", model=model, tokenizer=tokenizer)


def extract_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """Strip any trailing instruction text and parse the first valid JSON object."""
    cleaned = raw_text.split("### Instruction:")[0].strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


def validate_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate that the output matches the 6-key GuardPulse dispatch schema."""
    missing_keys = REQUIRED_KEYS - set(payload.keys())
    if missing_keys:
        raise ValueError(f"Missing required keys: {sorted(missing_keys)}")
    if payload["severity"] not in VALID_SEVERITIES:
        raise ValueError(
            f"Invalid severity '{payload['severity']}'. Expected one of {sorted(VALID_SEVERITIES)}"
        )
    if not isinstance(payload["missing_critical_info"], list):
        raise ValueError("'missing_critical_info' must be a list of strings.")
    if not isinstance(payload["requires_human_verification"], bool):
        raise ValueError("'requires_human_verification' must be a boolean.")
    return payload


def triage(pipe, report_text: str, max_new_tokens: int = 512, temperature: float = 0.2) -> str:
    """Run GuardPulse triage on a raw emergency report."""
    prompt = f"### Instruction:\n{report_text.strip()}\n\n### Response:\n"
    out = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        return_full_text=False,
    )
    return out[0]["generated_text"]


def main():
    parser = argparse.ArgumentParser(description="Run GuardPulse SLM emergency triage inference.")
    parser.add_argument(
        "--text",
        type=str,
        default="URGENT!! NH-48 bypass flooded, 2 cars stuck, signal weak, no idea how many injured, plz send help!",
        help="Unstructured emergency report or SOS message.",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=DEFAULT_ADAPTER,
        help="Hugging Face adapter ID or local path to downloaded Kaggle variation.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    print(f"Loading {BASE_MODEL} + {args.adapter} ...")
    pipe = load_guardpulse(BASE_MODEL, args.adapter)

    raw_output = triage(pipe, args.text, args.max_new_tokens, args.temperature)
    parsed = extract_json(raw_output)

    if parsed is None:
        print("Raw output (could not parse as JSON):")
        print(raw_output)
        return

    try:
        validated = validate_payload(parsed)
        print(json.dumps(validated, indent=2))
    except ValueError as exc:
        print(f"Schema warning: {exc}")
        print(json.dumps(parsed, indent=2))


if __name__ == "__main__":
    main()
