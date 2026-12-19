import os
import json

from dotenv import load_dotenv
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq


load_dotenv()

INPUT_FILE = "results1.jsonl"
OUTPUT_FILE = "evaluated_results1.jsonl"


# Custom Groq model for DeepEval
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


# Load RAG generated results
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]


# Load already completed evaluations
completed = {}

if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                saved_result = json.loads(line)
                if "test_index" in saved_result:
                    completed[saved_result["test_index"]] = saved_result


print(f"Already completed: {len(completed)}/{len(results)}")


# Evaluate only pending tests
for index, result in enumerate(results, start=1):
    if index in completed:
        print(f"Skipping test {index}: already evaluated")
        continue

    print(f"\nEvaluating test {index}/{len(results)}")

    try:
        test_case = LLMTestCase(
            input=result["question"],
            actual_output=result["actual_answer"],
            expected_output=result["expected_answer"],
            retrieval_context=[result["context"]],
        )

        answer_relevancy = AnswerRelevancyMetric(threshold=0.7, model=groq_model)

        faithfulness = FaithfulnessMetric(threshold=0.7, model=groq_model)

        context_relevancy = ContextualRelevancyMetric(threshold=0.7, model=groq_model)

        correctness = GEval(
            name="Correctness",
            criteria=(
                "Determine whether the actual output is factually correct "
                "based on the expected output. Penalize factual errors "
                "and unsupported claims."
            ),
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            threshold=0.7,
            model=groq_model,
        )

        # Measure all metrics
        answer_relevancy.measure(test_case)
        faithfulness.measure(test_case)
        context_relevancy.measure(test_case)
        correctness.measure(test_case)

        evaluated_result = {
            **result,
            "test_index": index,
            "answer_relevancy": answer_relevancy.score,
            "faithfulness": faithfulness.score,
            "context_relevancy": context_relevancy.score,
            "correctness": correctness.score,
        }

        # Save immediately after each completed test
        with open(OUTPUT_FILE, "a", encoding="utf-8") as file:
            file.write(json.dumps(evaluated_result, ensure_ascii=False) + "\n")
            file.flush()

        completed[index] = evaluated_result

        print("Answer Relevancy:", answer_relevancy.score)
        print("Faithfulness:", faithfulness.score)
        print("Contextual Relevancy:", context_relevancy.score)
        print("Correctness:", correctness.score)
        print("Saved test", index)

    except Exception as error:
        error_message = str(error).lower()

        if "429" in error_message or "rate_limit" in error_message:
            print("\nGroq API rate limit reached.")
            print("Completed results are safely saved.")
            print("Run this file again after the quota resets.")
            break

        raise


if len(completed) == len(results):
    print("\nAll tests completed!")
else:
    print(f"\nEvaluation paused. Completed: {len(completed)}/{len(results)}")

print("Results saved in", OUTPUT_FILE)
