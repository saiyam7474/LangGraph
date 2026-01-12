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
agent = create_agent(model=llm, tools=tools, system_prompt=SystemMessage(content="You are an intelligent agent that uses web search to answer user queries. Provide detailed answers along with sources."))


def main():
    print("Hello from agentic-ai!")
    result = agent.invoke(
        {"messages": [HumanMessage(content="What's the weather like in Tokyo?"), HumanMessage(content="Can you also tell me about the latest news in technology?")]}
    )
    print(result)


if __name__ == "__main__":
    main()
