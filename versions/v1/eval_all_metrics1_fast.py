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
from deepeval.evaluate import CacheConfig
from deepeval import evaluate

from langchain_groq import ChatGroq


load_dotenv()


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


# Load RAG results
with open("results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file]


questions_tests = []

for i, result in enumerate(results, start=1):
    print(f"\nPreparing test {i}/{len(results)}")

    context = result["context"]

    if isinstance(context, str):
        retrieval_context = [context]
    else:
        retrieval_context = context

    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=retrieval_context,
    )

    questions_tests.append(test_case)


# Initialize metrics with Groq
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


# Run evaluation
evaluation_results = evaluate(
    test_cases=questions_tests,
    metrics=[answer_relevancy, faithfulness, context_relevancy, correctness],
    cache_config=CacheConfig(use_cache=False, write_cache=False),
)


# Extract evaluation scores
evaluated_results = []

for i, (original_result, test_result) in enumerate(
    zip(results, evaluation_results.test_results), start=1
):
    answer_relevancy_score = None
    faithfulness_score = None
    context_relevancy_score = None
    correctness_score = None

    print(f"\nTest {i} Metrics:")

    for metric in test_result.metrics_data or []:
        metric_name = metric.name.strip().lower()

        if metric_name == "answer relevancy":
            answer_relevancy_score = metric.score

        elif metric_name == "faithfulness":
            faithfulness_score = metric.score

        elif metric_name == "contextual relevancy":
            context_relevancy_score = metric.score

        elif metric_name.startswith("correctness"):
            correctness_score = metric.score

    evaluated_result = {
        **original_result,
        "answer_relevancy": answer_relevancy_score,
        "faithfulness": faithfulness_score,
        "context_relevancy": context_relevancy_score,
        "correctness": correctness_score,
    }

    evaluated_results.append(evaluated_result)

    print("Answer Relevancy:", answer_relevancy_score)
    print("Faithfulness:", faithfulness_score)
    print("Contextual Relevancy:", context_relevancy_score)
    print("Correctness:", correctness_score)


# Save final evaluation results
with open("evaluated_results1.jsonl", "w", encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")


print("\nDone! Results saved to evaluated_results1.jsonl")
