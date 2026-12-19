import json
from statistics import mean
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load your actual V3 evaluation results
input_file = BASE_DIR / "evaluated_results3.jsonl"
with open(input_file, "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

if not results:
    raise ValueError("No evaluation results found!")

required_metrics = [
    "answer_relevancy",
    "faithfulness",
    "context_relevancy",
    "correctness",
]

for index, result in enumerate(results, start=1):
    missing = [m for m in required_metrics if m not in result]
    if missing:
        raise ValueError(f"Record {index} is missing metrics: {missing}")

experiment = {
    "experiment": "experiment_v3",
    "retriever_k": 3,
    "number_of_test_cases": len(results),
    "metrics": {
        metric: mean(float(r[metric]) for r in results) for metric in required_metrics
    },
}

output_file = BASE_DIR / "versions" / "v3" / "experiment_v3.json"
output_file.parent.mkdir(parents=True, exist_ok=True)

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(experiment, file, indent=4)

print(f"Experiment saved to {output_file}")
print(json.dumps(experiment, indent=4))
