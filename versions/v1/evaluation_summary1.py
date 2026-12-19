import json
from statistics import mean

# Load saved Groq evaluation results
with open("evaluated_results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

metrics = ["answer_relevancy", "faithfulness", "context_relevancy", "correctness"]

threshold = 0.7

print("\n========== GROQ RAG EVALUATION SUMMARY ==========\n")

print(f"Total Evaluated Tests: {len(results)}")
print(f"Evaluation Threshold: {threshold}\n")

for metric in metrics:
    # Get available scores for this metric
    scores = [
        result[metric]
        for result in results
        if metric in result and result[metric] is not None
    ]

    if not scores:
        print(f"{metric.replace('_', ' ').title()}: No scores available\n")
        continue

    average_score = mean(scores)

    passed = sum(score >= threshold for score in scores)
    failed = len(scores) - passed

    pass_rate = (passed / len(scores)) * 100

    print(metric.replace("_", " ").title())
    print(f"Average Score : {average_score:.2f}")
    print(f"Passed        : {passed}/{len(scores)}")
    print(f"Failed        : {failed}/{len(scores)}")
    print(f"Pass Rate     : {pass_rate:.1f}%")
    print()

print("=================================================")
