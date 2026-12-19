import os
from dotenv import load_dotenv

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq

load_dotenv()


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


test_case = LLMTestCase(
    input="What do penguins eat?",
    actual_output="Penguins primarily eat fish, krill, and squid.",
    expected_output="Penguins eat fish, krill, and squid.",
)

groq_model = GroqEvalModel()

correctness_metric = GEval(
    name="Correctness",
    criteria=(
        "Evaluate whether the actual output is factually correct "
        "compared with the expected output. Penalize factual errors "
        "and unsupported information."
    ),
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.7,
    model=groq_model,
)

correctness_metric.measure(test_case)

print("Correctness Score:", correctness_metric.score)
print("Reason:", correctness_metric.reason)
print("Passed:", correctness_metric.is_successful())
