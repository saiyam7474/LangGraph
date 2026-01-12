from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from tavily import TavilyClient
from pydantic import BaseModel, Field
from typing import List
from langchain_core.messages import SystemMessage

load_dotenv()

tavily = TavilyClient()

class Source(BaseModel):
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    answer: str = Field(description="The answer to the user's question")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")


class MultiAgentResponse(BaseModel):
    reponses: List[AgentResponse] = Field(default_factory=list, description="One Agent response per user message")
    
# @tool
# def search(searchQuery: str) -> str:
#     """
#     Tool that searches the web for a given query.
#     Args:
#         searchQuery (str): The search query.
#     Returns:
#         str: The search results.
#     """
#     print(f"Searching the web for: {searchQuery}")
#     return tavily.search(query=searchQuery)
#     # return "Tokyo weather is Sunny, 25°C"

llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
tools = [TavilySearch()]
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=MultiAgentResponse,
    system_prompt=SystemMessage(content=(
        "You are an intelligent agent that uses web search to answer user queries. "
        "Return a JSON object matching the MultiAgentResponse model containing a `responses` array. "
        "Produce one `AgentResponse` entry per user message, in the same order, and include only the sources used for that specific answer."
    )),
)


def main():
    print("Hello from agentic-ai!")
    messages = [
        HumanMessage(content="What's the weather like in Tokyo?"),
        HumanMessage(content="Can you also tell me about the latest news in technology?")
    ]

    # Invoke the agent once with all messages; expect a MultiAgentResponse
    res = agent.invoke({"messages": messages})
    # if hasattr(res, "json"):
    #     print(res.json(indent=2))
    # elif hasattr(res, "dict"):
    #     from json import dumps

    #     print(dumps(res.dict(), indent=2))
    # else:
    #     print(res)
    print(res)


if __name__ == "__main__":
    main()
