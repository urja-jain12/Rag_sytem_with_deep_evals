import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from RAG1.agent import ask
import json
import os

# Correct dataset filename
input_file = "eval_dataset.json"
output_file = "results2.jsonl"

results = []

# Check whether dataset exists
if not os.path.exists(input_file):
    raise FileNotFoundError(f"{input_file} not found. Please check the project folder.")

# Read dataset
with open(input_file, "r", encoding="utf-8") as file:
    test_cases = [json.loads(line) for line in file if line.strip()]

print(f"Total test cases: {len(test_cases)}")

# Generate RAG answers
for index, test_case in enumerate(test_cases, start=1):
    question = test_case["question"]
    expected_answer = test_case["expected_answer"]

    print(f"\nProcessing Question {index}/{len(test_cases)}")
    print(f"Question: {question}")

    rag_result = ask(question)

    result = {
        "question": question,
        "expected_answer": expected_answer,
        "actual_answer": rag_result["answer"],
        "context": rag_result["context"],
    }

    results.append(result)

    print(f"Answer: {rag_result['answer']}")

# Save results
with open(output_file, "w", encoding="utf-8") as file:
    for result in results:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")

print(f"\nDone! {len(results)} results saved to {output_file}")
