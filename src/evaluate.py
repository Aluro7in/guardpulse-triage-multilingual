import argparse
import json
from collections import Counter
from pathlib import Path
from typing import List

from .model import DEFAULT_ADAPTER_ID, DEFAULT_BASE_MODEL, GuardPulseModel


def load_reports(path: Path) -> List[str]:
    reports = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict) and "text" in item:
                reports.append(item["text"])
            elif isinstance(item, str):
                reports.append(item)
    return reports


def main():
    parser = argparse.ArgumentParser(description="Batch-evaluate GuardPulse SLM on JSONL reports.")
    parser.add_argument("--input", type=Path, required=True, help="Path to JSONL file with {'text': ...} rows.")
    parser.add_argument("--output", type=Path, default=Path("eval_results.jsonl"))
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", type=str, default=DEFAULT_ADAPTER_ID)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    reports = load_reports(args.input)
    print(f"Loaded {len(reports)} reports from {args.input}")

    model = GuardPulseModel(base_model=args.base_model, adapter_id=args.adapter)

    valid_json_count = 0
    schema_ok_count = 0
    latencies = []
    severity_counts = Counter()

    with args.output.open("w", encoding="utf-8") as out_f:
        for idx, text in enumerate(reports, start=1):
            res = model.predict(
                text,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            res["input"] = text
            out_f.write(json.dumps(res) + "\n")

            if res["valid_json"]:
                valid_json_count += 1
            if res["schema_ok"]:
                schema_ok_count += 1
                severity_counts[res["payload"]["severity"]] += 1
            latencies.append(res["latency_seconds"])

            status = "OK" if res["schema_ok"] else "WARN"
            print(f"[{idx}/{len(reports)}] {status} | {res['latency_seconds']}s")

    n = max(len(reports), 1)
    avg_latency = sum(latencies) / n if latencies else 0.0
    print("\n--- Evaluation Summary ---")
    print(f"Valid JSON rate:   {valid_json_count}/{len(reports)} ({valid_json_count / n:.1%})")
    print(f"Schema match rate: {schema_ok_count}/{len(reports)} ({schema_ok_count / n:.1%})")
    print(f"Avg latency:       {avg_latency:.2f}s / report")
    print(f"Severity mix:      {dict(severity_counts)}")
    print(f"Detailed results saved to {args.output}")


if __name__ == "__main__":
    main()
