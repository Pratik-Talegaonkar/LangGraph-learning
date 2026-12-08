from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model = "qwen/qwen3.8-27b")

class JokeState(TypedDict) :
    topic: str
    joke: str
    explanation: str

def joke(state: JokeState) :
    prompt = f"Generate a joke the following topic : {state['topic']}"
    joke = model.invoke(prompt).content 

    return {'joke' : joke}

def explanation(state: JokeState) :
    prompt = f"Explain the following joke : {state['joke']}"
    explanation = model.invoke(prompt).content

    return {'explanation' : explanation}

checkpoint = InMemorySaver()
graph = StateGraph(JokeState)

#add nodes
graph.add_node('joke',joke)
graph.add_node('explanation',explanation)

#add edges
graph.add_edge(START,'joke')
graph.add_edge('joke','explanation')
graph.add_edge('explanation',END)

initial_state = {
    'topic': 'AI Engineering'
}

workflow = graph.compile(checkpointer=checkpoint)
config = {"configurable": {"thread_id":"1"}}
workflow.invoke(initial_state,config=config)

#print(output['topic'])
#print(output['joke'])
#print(output['explanation'])

print(workflow.get_state(config=config))