# Model Summary

**GuardPulse SLM** (`Moi7/adaption_emergency_threat_triage`) is a **LoRA-adapted Gemma 3 4B** (`google/gemma-3-4b-pt`) small language model built end-to-end on [Adaption](https://adaptionlabs.ai) for emergency dispatch and geospatial threat triage. It converts noisy, unstructured field inputs—citizen SOS messages, weather alerts, and infrastructure incident logs—into strictly formatted, grounded JSON dispatch payloads without hallucinating missing coordinates, unit counts, or phone numbers.

* **Architecture:** `google/gemma-3-4b-pt` (~4B parameters) with a LoRA adapter (`r=32`, `alpha=64`, `lora_dropout=0`, 7 linear target modules)
* **Training Data:** `emergency_threat_triage` (seed: 5,000 rows; augmented: 19,999 rows; AutoScientist trained on 19,584 adapted rows)
* **Evaluation Highlights:** Improved on-domain win rate from **30% → 70%** (+40 pts) and general win rate from **39% → 61%** (+22 pts) against the unmodified `google/gemma-3-4b-pt` base model
* **Open Weights:**
  * Hugging Face: https://huggingface.co/Moi7/adaption_emergency_threat_triage
  * Kaggle Model: https://www.kaggle.com/models/mohdowais7/guardpulse-slm
  * Kaggle Dataset: https://www.kaggle.com/datasets/mohdowais7/adaption-emergency-threat-triage
  * GitHub: https://github.com/Aluro7in/guardpulse-triage-multilingual

## Usage

Load the base model and merge the LoRA adapter using `transformers` and `peft`:

```bash
pip install torch transformers peft accelerate
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

BASE = "google/gemma-3-4b-pt"
ADAPTER = "Moi7/adaption_emergency_threat_triage"  # or local path to downloaded Kaggle variation

base = AutoModelForCausalLM.from_pretrained(BASE, dtype="auto", device_map="auto")
# Merge LoRA weights into base for faster inference
model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
model.eval()
tokenizer = AutoTokenizer.from_pretrained(BASE)

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Trained on raw text in this frame (base model has no chat template)
prompt = (
    "### Instruction:\n"
    "URGENT!! NH-48 bypass flooded, 2 cars stuck, signal weak, no idea how many injured, plz send help!\n\n"
    "### Response:\n"
)
out = pipe(prompt, max_new_tokens=512, do_sample=True, temperature=0.6, return_full_text=False)
print(out[0]["generated_text"].split("### Instruction:")[0].strip())
```

* **Input Shape:** Raw text wrapped in the `### Instruction:\n<report>\n\n### Response:\n` prompt frame.
* **Output Shape:** A strict, valid JSON object containing exactly six keys:
  * `severity`: `"P0_CRITICAL"`, `"P1_HIGH"`, `"P2_MEDIUM"`, or `"P3_LOW"`
  * `hazard_type`: concise hazard category (e.g., `"flood"`, `"earthquake"`, `"fire"`, `"power_grid"`, `"cyclone"`, `"landslide"`, `"chemical_leak"`, `"unknown"`)
  * `extracted_location`: exact place/landmark mentioned in the prompt, or `null` if missing
  * `missing_critical_info`: list of strings specifying missing dispatch-critical details
  * `recommended_action`: concise, grounded first-response protocol without invented phone numbers, unit counts, or unverified facts
  * `requires_human_verification`: boolean (`true` or `false`)
* **Known & Preventable Failures:** Outputs may occasionally include trailing text if not stopped on `### Instruction:` or parsed defensively with a JSON validator. Ambiguous severity cases may skew toward `P0_CRITICAL` due to seed dataset imbalance (86.30% `P0_CRITICAL`); downstream pipelines should enforce schema validation and human review.

## System

GuardPulse is designed as a **standalone triage component** intended to sit inside a broader emergency-response or geospatial threat-intelligence pipeline (e.g., routing citizen SOS alerts or field logs into GIS dashboards).

* **Input Requirements:** Short, unstructured text reports (panic language, abbreviations, and missing fields are supported; trained on English text).
* **Downstream Dependencies:** Downstream systems must run a strict JSON parser/schema validator, route `requires_human_verification: true` payloads to human operators, and maintain a fallback escalation path for malformed or unparseable responses.

## Implementation requirements

* **Training Platform:** Trained end-to-end using Adaption's managed **AutoScientist** SFT pipeline (no manual local GPU cluster required).
* **Software Stack:** PyTorch, Hugging Face `transformers`, `peft`, `accelerate`, and Adaption (`Adaptive Data`, `Visualize`, `AutoScientist`).
* **Training Hyperparameters:**
  * Method: Supervised Fine-Tuning (SFT) with LoRA
  * Precision: BF16 mixed precision training with full-precision **FP32** master weights exported to `adapter_model.safetensors` (~272 MB unpacked bundle)
  * `lora_r`: `32` | `lora_alpha`: `64` | `lora_dropout`: `0`
  * Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  * Epochs: `3` | `n_evals`: `5` | `batch_size`: `max`
  * Learning rate: `5e-5` | Scheduler: `cosine` (`warmup_ratio`: `0.1`, `min_lr_ratio`: `0.1`, `scheduler_num_cycles`: `0.5`, `weight_decay`: `0.01`, `max_grad_norm`: `1`)
* **Inference Requirements:** Merged 4B model typically requires ~8–10 GB of VRAM in BF16/FP16 (fits on a single consumer/cloud GPU such as an L4, T4, or RTX 3090/4090).

# Model Characteristics

## Model initialization

Fine-tuned from the pre-trained base model **`google/gemma-3-4b-pt`** (not trained from scratch).

## Model stats

* **Total Model Size (Merged):** ~4 billion parameters (`google/gemma-3-4b-pt` base)
* **Adapter Bundle Size:** ~271.96 MB (`adapter_model.safetensors`, `adapter_config.json`, tokenizer files, and metadata)
* **Trainable Adapter Configuration:** LoRA rank `r=32`, alpha `64`, across 7 linear projection modules per layer
* **Latency:** Not formally benchmarked across standardized hardware; depends on GPU memory bandwidth and `max_new_tokens`.

## Other details

* **Pruning:** Not pruned.
* **Quantization:** Not quantized (trained in BF16 mixed precision; trainable LoRA weights saved as full-precision FP32 tensors).
* **Differential Privacy:** No formal differential privacy mechanism was applied, as training used synthetic emergency-triage scenarios generated via Adaption Adaptive Data rather than real personal or patient records.

# Data Overview

## Training data

* **Source:** Synthetically generated using **Adaption Adaptive Data (Invent a Dataset)** under the dataset name `emergency_threat_triage`.
* **Seed Dataset (`ed8fdc6e-97ae-4c35-81d3-9e9183713b07`):** 5,000 instruction-response pairs (avg prompt: 24 words; avg completion: 65 words; English; Quality Score: **7.2 / Grade B**; Diversity Score: **0.35**).
  * Pre-training JSON audit: 4,963 valid JSON rows (99.26%), 37 invalid JSON rows (0.74%), 100% required-key coverage across valid rows, and 505 rows (10.10%) with `extracted_location: null`.
  * Seed severity distribution: `P0_CRITICAL` (86.30%), `P1_HIGH` (11.06%), `P2_MEDIUM` (1.38%), `P3_LOW` (0.52%).
* **Augmented Dataset (`5c42d982-1bfe-4415-b42c-bbe57f6e9410`):** Expanded to **19,999 rows** (avg prompt: 137 words; avg completion: 392 words).
* **Final AutoScientist Training Mixture:** **19,584 rows** of adapted data across: medical (29%), geography (23%), news (11%), governance (8%), science (6%), code (6%), how-to (4%), academic-education (4%), writing-editing-communication (4%), agriculture (2%), personal-growth (2%), corporate-business (2%), and language (1%).
* **Kaggle Dataset Link:** https://www.kaggle.com/datasets/mohdowais7/adaption-emergency-threat-triage

## Demographic groups

The dataset consists of synthetic emergency reports and contains no real personally identifiable information (PII) or demographic labels. Prompts reference general public-safety, weather, and medical scenarios without structured demographic attributes.

## Evaluation data

Evaluation was conducted automatically by **Adaption AutoScientist** across:
1. An **in-distribution held-out test set** drawn from the `emergency_threat_triage` task distribution.
2. A **broader General evaluation suite** measuring win rate across general tasks to monitor retention and generalization.

# Evaluation Results

## Summary

| Evaluation Suite | Base Model (`google/gemma-3-4b-pt`) | GuardPulse (Adapted) | Gain |
| :--- | :---: | :---: | :---: |
| **Emergency Threat Triage Win Rate** *(on-domain)* | **30%** | **70%** | **+40 pts** |
| **General Win Rate** *(across general tasks)* | **39%** | **61%** | **+22 pts** |

* AutoScientist Run ID: `adaption_gemma_3_4b_pt_emergency_threat_triage_e02fe432`
* Hugging Face Evaluation & Export: https://huggingface.co/Moi7/adaption_emergency_threat_triage

## Subgroup evaluation results

No formal demographic subgroup disaggregation was performed, as the dataset contains no demographic labels. Operational hazard-level auditing in **Adaption Visualize** (5,000-row seed set) showed:
* Recommended actions aligned closely with hazard categories (medical care for medical emergencies, search & rescue for floods/landslides, containment for chemical leaks, security for civil unrest).
* `requires_human_verification` was triggered most frequently when `extracted_location` was missing, unclear, or conflicting, and least frequently when a precise location was provided.

## Fairness

Because the training data is synthetic and unlabelled for protected demographic groups, formal demographic parity or equalized-odds metrics were not computed. Operational consistency was tracked via:
* **Schema & Grounding Baseline:** Zero-hallucination constraints requiring `null` for missing locations and `missing_critical_info` flags instead of guessing.
* **Known Bias:** Heavy `P0_CRITICAL` skew (86.30% in the seed dataset) can cause over-escalation on routine or low-severity inputs.

## Usage limitations

* **Not for Autonomous Life-Safety Decisions:** GuardPulse is an assistive triage tool for human dispatchers and infrastructure analysts—not a replacement for certified emergency services or medical professionals.
* **Severity Calibration Required:** Due to the `P0_CRITICAL` imbalance in the seed dataset, operators should calibrate severity thresholds against local `P2_MEDIUM` and `P3_LOW` historical logs before production use.
* **Language Scope:** Despite the broader project roadmap for multilingual triage, this trained checkpoint was trained on **English (`en`)** data.

## Ethics

* **Hallucination & Safety Risk:** In emergency triage, inventing a location, casualty count, or phone number can misroute responders and cause harm.
* **Mitigations:** The training blueprint strictly enforces `null` for unknown locations, explicit `missing_critical_info` lists, grounded `recommended_action` text without fabricated numbers/unit counts, and a `requires_human_verification` boolean flag so human-in-the-loop verification remains mandatory.
* **Privacy:** All training records were synthetically generated on Adaption; no real emergency calls or citizen personal data were used.
