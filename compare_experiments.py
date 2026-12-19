import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# These are the experiment summary files.
FILES = [
    BASE_DIR / "experiment_v1.jsonl",
    BASE_DIR / "experiment_v2.jsonl",
    BASE_DIR / "experiment_v3.json",
]

experiments = []

for path in FILES:
    if not path.exists():
        print(f"SKIPPED: {path.name} (file missing)")
        continue

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        experiments.append(data)
        print(f"Loaded: {path.name}")

    except json.JSONDecodeError as error:
        print(f"INVALID JSON: {path.name}: {error}")

print("\nEXPERIMENT COMPARISON")
print("-" * 65)

for experiment in experiments:
    print(f"\nExperiment: {experiment.get('experiment', 'Unknown')}")
    print(f"Retriever K: {experiment.get('retriever_k', 'Unknown')}")
    print(f"Test cases: {experiment.get('number_of_test_cases', 'Unknown')}")

    for metric, score in experiment.get("metrics", {}).items():
        print(f"{metric}: {score:.4f}")

print("\nNOTE: Only verified, independently generated experiment results")
print("should be used for your final research comparison.")
