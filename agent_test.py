import os

from deepagents import AsyncSubAgent, create_deep_agent
from langchain_openai import ChatOpenAI

subagents = [
    AsyncSubAgent(
        name="researcher",
        description="Long-running research agent for deep, multi-source analysis.",
        graph_id="research_agent",
        url="https://my-deployment.langsmith.dev",
    ),
]

model = ChatOpenAI(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    base_url="https://openai.com",
)

agent = create_deep_agent(  
    model=model,
    subagents=subagents,
)