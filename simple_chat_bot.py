from typing import TypedDict, Literal, Annotated
from langchain_groq import ChatGroq
from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

model = ChatGroq(model = "qwen/qwen3.8-27b")

class ChatState(TypedDict) :
    messages: Annotated[list[BaseModel], add_messages]

def chat_node(state: ChatState) :
    messages = state['messages']

    response = model.invoke(messages).content

    return {'messages' : [response]}

checkpointer = MemorySaver()

graph = StateGraph(ChatState)

# add nodes 

graph.add_node('chat_node', chat_node)

# add edges
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

workflow = graph.compile(checkpointer=checkpointer)

initial_state = {
    'messages' : [HumanMessage(content='What is the full form of AI? Tell me just the full form.')]
}

thread_id = '1'

while True :
    user_message = input('')

    print("User: ", user_message)

    if user_message.strip().lower() in ['exit', 'quit', 'bye'] :
        break

    config = {'configurable': {'thread_id': thread_id} }
    response = workflow.invoke({'messages': [HumanMessage(content=user_message)]}, config=config)

    print('AI Message: ', response['messages'][-1].content)