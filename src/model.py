import time
from typing import Any, Dict

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from .schema import parse_and_validate

DEFAULT_BASE_MODEL = "google/gemma-3-4b-pt"
DEFAULT_ADAPTER_ID = "Moi7/adaption_emergency_threat_triage"


class GuardPulseModel:
    """Wrapper around Gemma 3 4B + GuardPulse LoRA adapter for emergency triage."""

    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        adapter_id: str = DEFAULT_ADAPTER_ID,
        merge_weights: bool = True,
    ):
        self.base_model = base_model
        self.adapter_id = adapter_id

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype="auto",
            device_map="auto",
        )
        peft_model = PeftModel.from_pretrained(base, adapter_id)
        self.model = peft_model.merge_and_unload() if merge_weights else peft_model
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)

    @staticmethod
    def format_prompt(report_text: str) -> str:
        """Apply the exact raw-text instruction template used during AutoScientist SFT."""
        return f"### Instruction:\n{report_text.strip()}\n\n### Response:\n"

    def predict(
        self,
        report_text: str,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Run triage on a single emergency report and return validated JSON + latency."""
        prompt = self.format_prompt(report_text)
        t0 = time.perf_counter()

        outputs = self.pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            return_full_text=False,
        )
        latency_s = time.perf_counter() - t0
        raw_text = outputs[0]["generated_text"]

        result = parse_and_validate(raw_text)
        result["latency_seconds"] = round(latency_s, 3)
        return result
