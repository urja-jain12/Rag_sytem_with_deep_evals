import os

import RAG1.tools as tl

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.messages import SystemMessage, HumanMessage

from .tools import collecting_info

load_dotenv()

# Initialize OpenAI LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini", temperature=0, api_key=os.getenv("OPENAI_API_KEY")
)


def ask(question) -> dict:
    """Retrieve PDF context and answer the question."""

    # Reset previous retrieved context
    tl.last_retrieved_context = []

    # Step 1: Retrieve information from PDF
    context = collecting_info.invoke({"query": question})

    # Step 2: Ask LLM using retrieved context
    messages = [
        SystemMessage(
            content=(
                "You are a question-answering assistant for a PDF. "
                "Answer only using the provided context. "
                "If the context does not contain the answer, "
                "say that the PDF does not provide enough information."
            )
        ),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
    ]

    response = llm.invoke(messages)

    return {"answer": response.content, "context": context}
