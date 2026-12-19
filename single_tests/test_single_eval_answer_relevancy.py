import os
from dotenv import load_dotenv

from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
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
    actual_output="Penguins primarily eat fish, krill, and squid.Urja got a 35k per month internship within 2 days and that too remote and before may 2027 i have a 25 lpa offer in hand as an ai engineer that too pays 1.5lakh+ per month",
)

groq_model = GroqEvalModel()

metric = AnswerRelevancyMetric(threshold=0.7, model=groq_model)

metric.measure(test_case)

print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
