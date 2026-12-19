import os
import json
import time

from dotenv import load_dotenv
from groq import RateLimitError
from langchain_groq import ChatGroq
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval,
)
from deepeval.test_case import LLMTestCaseParams

load_dotenv()


# -------------------------------
# 1. Groq evaluation model
# -------------------------------


class GroqEvalModel(DeepEvalBaseLLM):
    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
            api_key=os.getenv("GROQ_API_KEY"),
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return response.content

    def get_model_name(self):
        return "Groq GPT OSS 120B"


groq_model = GroqEvalModel()


# -------------------------------
# 2. File paths
# -------------------------------

INPUT_FILE = "results3.jsonl"
OUTPUT_FILE = "evaluated_results3.jsonl"


# -------------------------------
# 3. Load test cases
# -------------------------------

test_cases_data = []

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            test_cases_data.append(json.loads(line))

print(f"Total test cases loaded: {len(test_cases_data)}")


# -------------------------------
# 4. Create evaluation metrics
# -------------------------------

answer_relevancy = AnswerRelevancyMetric(
    threshold=0.7, model=groq_model, async_mode=False
)

faithfulness = FaithfulnessMetric(threshold=0.7, model=groq_model, async_mode=False)

contextual_relevancy = ContextualRelevancyMetric(
    threshold=0.7, model=groq_model, async_mode=False
)

correctness = GEval(
    name="Correctness",
    criteria="Determine whether the actual output is factually correct compared with the expected output.",
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.7,
    model=groq_model,
    async_mode=False,
)

metrics = {
    "answer_relevancy": answer_relevancy,
    "faithfulness": faithfulness,
    "context_relevancy": contextual_relevancy,
    "correctness": correctness,
}


# -------------------------------
# 5. Resume completed evaluations
# -------------------------------

completed_indexes = set()

if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                if "test_index" in record:
                    completed_indexes.add(record["test_index"])

print(f"Already completed: {len(completed_indexes)} tests")


# -------------------------------
# 6. Helper to read input fields
# -------------------------------


def get_field(data, possible_names, default=None):
    for name in possible_names:
        if name in data and data[name] is not None:
            return data[name]
    return default


# -------------------------------
# 7. Sequential evaluation
# -------------------------------

for index, data in enumerate(test_cases_data):
    if index in completed_indexes:
        print(f"Skipping test {index + 1}/{len(test_cases_data)}")
        continue

    print(f"\nEvaluating test {index + 1}/{len(test_cases_data)}")

    question = get_field(data, ["question", "input", "query"])
    actual_output = get_field(data, ["actual_output", "answer", "response"])
    context = get_field(data, ["retrieval_context", "context", "contexts"], [])
    expected_output = get_field(
        data, ["expected_output", "expected_answer", "ground_truth"]
    )

    if question is None or actual_output is None or expected_output is None:
        raise ValueError(
            f"Missing required fields in test {index + 1}. "
            f"Available fields: {list(data.keys())}"
        )

    if isinstance(context, str):
        context = [context]

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        retrieval_context=context,
        expected_output=expected_output,
    )

    scores = {}
    reasons = {}

    for metric_name, metric in metrics.items():
        print(f"  Running {metric_name}...")

        success = False

        for attempt in range(5):
            try:
                metric.measure(test_case)

                scores[metric_name] = metric.score
                reasons[metric_name] = metric.reason

                success = True
                print(f"  {metric_name}: {metric.score}")

                # Small pause between Groq requests
                time.sleep(7)
                break

            except RateLimitError:
                wait_time = 15 * (attempt + 1)
                print(f"  Groq rate limit reached. Waiting {wait_time} seconds...")
                time.sleep(wait_time)

        if not success:
            raise RuntimeError(
                f"Could not complete {metric_name} for test "
                f"{index + 1} after 5 attempts. "
                f"Run this script again later to resume."
            )

    # Save only after all four metrics finish successfully
    result = {
        "test_index": index,
        "input": question,
        "actual_output": actual_output,
        "expected_output": expected_output,
        "scores": scores,
        "reasons": reasons,
    }

    with open(OUTPUT_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"Test {index + 1} completed and saved!")


print("\nAll test cases evaluated successfully!")
print(f"Results saved in {OUTPUT_FILE}")
