from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_classic.agents import create_react_agent
from langchain_classic.agents import AgentExecutor
from langchain_openai import ChatOpenAI
from langchain_classic import hub
from pydantic import BaseModel, Field

load_dotenv()

class source(BaseModel):
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    answer: str = Field(description="The answer to the user's question")
    sources: list[source] = Field(default_factory=list, description="List of sources used to generate the answer")

tools = [TavilySearch()]
llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
react_prompt = hub.pull("hwchase17/react")

agent = create_react_agent(llm=llm, tools=tools, prompt=react_prompt, response_model=AgentResponse)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

def main():
    print("Hello from ReAct-search!")
    result = agent_executor.invoke(
        input = {
            "input": "What's the weather like in Tokyo?"
        }
    )
    print(result)

if __name__ == "__main__":
    main()