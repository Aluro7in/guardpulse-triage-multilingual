# GuardPulse: Multilingual Emergency Triage SLM

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-adaption__emergency__threat__triage-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Moi7/adaption_emergency_threat_triage)
[![Kaggle Model](https://img.shields.io/badge/Kaggle-guardpulse--slm-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/models/mohdowais7/guardpulse-slm)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle%20Dataset-emergency__threat__triage-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mohdowais7/adaption-emergency-threat-triage)
[![Base Model](https://img.shields.io/badge/Base%20Model-Gemma%203%204B%20PT-4285F4?logo=google&logoColor=white)](https://huggingface.co/google/gemma-3-4b-pt)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

**GuardPulse** is an open-weight **Gemma 3 4B** (`google/gemma-3-4b-pt`) LoRA-adapted small language model (SLM) built end-to-end on **[Adaption](https://adaptionlabs.ai)** (Adaptive Data, Visualize, and AutoScientist) for the **Adaptive Intelligence Challenge** (HackCulture × Adaption).

It transforms noisy, unstructured field inputs—citizen SOS messages, severe weather alerts, and infrastructure incident logs containing panic language, non-standard abbreviations, and incomplete location details—into **strict, grounded dispatch JSON payloads** without hallucinating missing coordinates, unit counts, or phone numbers.

---

## 🔗 Quick Links

| Resource | Link |
| :--- | :--- |
| **Live Model Weights (Hugging Face)** | [Moi7/adaption_emergency_threat_triage](https://huggingface.co/Moi7/adaption_emergency_threat_triage) |
| **Kaggle Model** | [mohdowais7/guardpulse-slm](https://www.kaggle.com/models/mohdowais7/guardpulse-slm) |
| **Kaggle Dataset** | [mohdowais7/adaption-emergency-threat-triage](https://www.kaggle.com/datasets/mohdowais7/adaption-emergency-threat-triage) |
| **GitHub Repository** | [Aluro7in/guardpulse-triage-multilingual](https://github.com/Aluro7in/guardpulse-triage-multilingual) |
| **Base Model** | [google/gemma-3-4b-pt](https://huggingface.co/google/gemma-3-4b-pt) |

---

## 📊 Performance vs. Baseline (AutoScientist Evaluation)

Evaluated automatically via **Adaption AutoScientist** against the unmodified `google/gemma-3-4b-pt` base model:

| Evaluation Suite | Base Model (`google/gemma-3-4b-pt`) | GuardPulse (Adapted) | Gain |
| :--- | :---: | :---: | :---: |
| **Emergency Threat Triage Win Rate** *(on-domain)* | **30%** | **70%** | **+40 pts** *(+70.2% run gain)* |
| **General Win Rate** *(across general tasks)* | **39%** | **61%** | **+22 pts** |

* **AutoScientist Run ID:** `adaption_gemma_3_4b_pt_emergency_threat_triage_e02fe432`
* **Experiment ID:** `e02fe432-ddd5-45a6-840f-cc0c6b505a10`
* **Job ID:** `8c8941bb-373f-4578-9557-73156a578da5`

---

## 🧾 Structured Output JSON Schema

GuardPulse is trained to return **only** a strict, valid JSON object (no markdown fences, preambles, or conversational filler) with exactly six required keys:

| Key | Type | Description |
| :--- | :--- | :--- |
| `severity` | `string` | Strictly one of `"P0_CRITICAL"`, `"P1_HIGH"`, `"P2_MEDIUM"`, or `"P3_LOW"` |
| `hazard_type` | `string` | Concise hazard category (e.g., `"flood"`, `"earthquake"`, `"fire"`, `"power_grid"`, `"cyclone"`, `"landslide"`, `"chemical_leak"`, `"unknown"`) |
| `extracted_location` | `string \| null` | Exact place or landmark mentioned in the prompt, or `null` if missing |
| `missing_critical_info` | `list[string]` | List of missing details needed for dispatch (e.g., casualty count, exact landmark) |
| `recommended_action` | `string` | Concise, grounded first-response protocol without invented phone numbers, unit counts, or unverified facts |
| `requires_human_verification` | `boolean` | `true` or `false` flag enforcing human-in-the-loop dispatch review |

---

## 🚀 Quickstart (Python / Transformers + PEFT)

### 1. Install Dependencies

```bash
pip install torch transformers peft accelerate
```

### 2. Run Inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

BASE = "google/gemma-3-4b-pt"
ADAPTER = "Moi7/adaption_emergency_threat_triage"

base = AutoModelForCausalLM.from_pretrained(BASE, dtype="auto", device_map="auto")
# Merge the LoRA weights into the base for faster inference
model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
model.eval()
tokenizer = AutoTokenizer.from_pretrained(BASE)

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Trained on raw text in this prompt frame (base model has no chat template)
prompt = (
    "### Instruction:\n"
    "URGENT!! NH-48 bypass flooded, 2 cars stuck, signal weak, "
    "no idea how many injured, plz send help!\n\n"
    "### Response:\n"
)

out = pipe(
    prompt,
    max_new_tokens=512,
    do_sample=True,
    temperature=0.6,
    return_full_text=False,
)
print(out[0]["generated_text"].split("### Instruction:")[0].strip())
```

---

## 🧠 Model & Training Architecture

* **Base Model:** `google/gemma-3-4b-pt` (~4B parameters)
* **Training Method:** Supervised Fine-Tuning (SFT) with **LoRA**
* **Precision:** Trained in BF16 mixed precision; trainable LoRA weights exported as full-precision **FP32** master tensors (`adapter_model.safetensors`, ~271.96 MB unpacked bundle)
* **LoRA Hyperparameters:**
  * `lora_r`: `32`
  * `lora_alpha`: `64`
  * `lora_dropout`: `0`
  * `lora_trainable_modules`: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
* **Optimization:**
  * `n_epochs`: `3` | `n_evals`: `5` | `batch_size`: `max`
  * `learning_rate`: `5e-5` | `lr_scheduler_type`: `cosine` (`warmup_ratio`: `0.1`, `min_lr_ratio`: `0.1`, `scheduler_num_cycles`: `0.5`)
  * `weight_decay`: `0.01` | `max_grad_norm`: `1` | `train_on_inputs`: `false`

---

## 📂 Dataset & Adaption Pipeline

### 1. Adaptive Data (`emergency_threat_triage`)
* **Seed Dataset (`ed8fdc6e-97ae-4c35-81d3-9e9183713b07`):** 5,000 instruction-response pairs generated via **Invent a Dataset** (avg prompt: 24 words; avg completion: 65 words; Quality Score: **7.2 / Grade B**; Diversity Score: **0.35**).
* **Augmented Dataset (`5c42d982-1bfe-4415-b42c-bbe57f6e9410`):** Expanded to **19,999 rows** (avg prompt: 137 words; avg completion: 392 words).
* **Final AutoScientist Training Mixture:** **19,584 rows** of adapted data across: medical (29%), geography (23%), news (11%), governance (8%), science (6%), code (6%), how-to (4%), academic-education (4%), writing-editing-communication (4%), agriculture (2%), personal-growth (2%), corporate-business (2%), and language (1%).

### 2. Pre-Training Audit (Adaption Visualize)
* **JSON Validity:** 4,963 valid JSON rows (**99.26%**), 37 invalid JSON rows removed during cleaning (**0.74%**), 100% required-key coverage across valid rows.
* **Severity Distribution:** `P0_CRITICAL` (86.30%), `P1_HIGH` (11.06%), `P2_MEDIUM` (1.38%), `P3_LOW` (0.52%).
* **Grounding Behavior:** `extracted_location` is `null` in 10.10% of rows; `requires_human_verification` is triggered most frequently when location is missing, unclear, or conflicting.
* **Action-to-Hazard Alignment:** Recommended protocols map tightly to hazard types (medical care for medical emergencies, search & rescue for floods/landslides, containment for chemical leaks, security for civil unrest).

---

## ⚠️ Limitations & Intended Use

* **Assistive Triage Only:** GuardPulse is built to support human dispatchers, NGOs, and infrastructure operators—not replace official emergency services or medical professionals. Always keep a human in the loop (`requires_human_verification`).
* **Severity Distribution Bias:** Because the seed dataset is heavily weighted toward `P0_CRITICAL` incidents (**86.30%**), downstream deployments should calibrate thresholds on local `P2_MEDIUM` and `P3_LOW` operational logs.
* **Language Scope:** While the project roadmap targets multilingual emergency triage, this trained checkpoint was trained on **English (`en`)** inputs.

---

## File Structure
guardpulse-triage-multilingual/
├── README.md                           # Full project overview, metrics, links & quickstart
├── requirements.txt                    # Dependencies (torch, transformers, peft, accelerate, jinja2)
├── inference.py                        # CLI entrypoint for single-report triage
├── configs/
│   └── training_config.json            # Exact AutoScientist LoRA & evaluation config
├── src/
│   ├── __init__.py                     # Package exports
│   ├── model.py                        # Gemma 3 4B + LoRA loader & inference wrapper
│   ├── schema.py                       # Strict 6-key JSON extractor & validator
│   ├── evaluate.py                     # Batch JSONL evaluator (validity, schema, latency)
│   └── renderer.py                     # Jinja2 renderer for prompts, Markdown & HTML
├── templates/
│   ├── chat_template.jinja             # Instruction frame for HF tokenizers
│   ├── dispatch_report.md.jinja        # Markdown dispatch brief template
│   └── incident_card.html.jinja        # Color-coded HTML incident card template
└── examples/
    └── sample_reports.jsonl            # Sample noisy emergency reports for testing


## 👤 Author

**Mohd Owais**
Built for the **Adaptive Intelligence Challenge** (HackCulture × Adaption), December 2026.

*Note: Base model `google/gemma-3-4b-pt` is governed by Google's Gemma Terms of Use.*
