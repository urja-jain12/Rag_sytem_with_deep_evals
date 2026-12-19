# # import RAG1.tools as tl
# # from .prompts import system_agent_prompt
# # from langchain_openai import ChatOpenAI
# # from .tools import collecting_info
# # from langchain.agents import create_agent
# # from langchain.messages import HumanMessage
# # from .objects import Answer

# # from langchain_groq import ChatGroq

# # llm = ChatGroq(
# #     model="llama-3.3-70b-versatile",
# #     temperature=0,
# #     api_key=os.getenv("GROQ_API_KEY")
# # )


# # def ask(question) -> dict:
# #     """Answer the user's question about the pdf"""

# #     tl.last_retrieved_context = []

# #     result = agent.invoke({"messages": [HumanMessage(content=question)]})

# #     structured_response = result["structured_response"]

# #     return {
# #         "answer": structured_response.answer,
# #         "context": structured_response.context,
# #     }


# # # print(ask("what is the diet of Penguins"))

# import os

# import RAG1.tools as tl

# from dotenv import load_dotenv
# from langchain_groq import ChatGroq
# from langchain.agents import create_agent
# from langchain.agents.structured_output import ToolStrategy
# from langchain.messages import HumanMessage

# from .prompts import system_agent_prompt
# from .tools import collecting_info
# from .objects import Answer


# # Load environment variables from .env
# load_dotenv()

# # Initialize Groq LLM
# llm = ChatGroq(
#     model="openai/gpt-oss-120b", temperature=0, api_key=os.getenv("GROQ_API_KEY")
# )

# # Create the agent
# agent = create_agent(
#     model=llm,
#     tools=[collecting_info],
#     system_prompt=system_agent_prompt,
#     response_format=ToolStrategy(Answer),
# )


# def ask(question) -> dict:
#     """Answer the user's question about the PDF."""

#     tl.last_retrieved_context = []

#     result = agent.invoke({"messages": [HumanMessage(content=question)]})

#     structured_response = result["structured_response"]

#     return {
#         "answer": structured_response.answer,
#         "context": structured_response.context,
#     }


# # Test:
# # print(ask("What is the diet of Penguins?"))

import os

import RAG1.tools as tl

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.messages import SystemMessage, HumanMessage

from .tools import collecting_info


load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b", temperature=0, api_key=os.getenv("GROQ_API_KEY")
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
