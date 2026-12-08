import sys
from langgraph.graph import StateGraph, END, START
from typing import TypedDict

# Ensure UTF-8 output encoding for terminal printing (prevents Windows UnicodeEncodeError with emojis)
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langchain_groq import ChatGroq
from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights
from dotenv import load_dotenv
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

load_dotenv()

llm = ChatGroq(
    model = "qwen/qwen3.8-27b",
    max_tokens=1000
)

class TravelState(TypedDict) :
    result: str
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int

def flight_agent(state: TravelState) :
    query = state["user_query"]
    flight_results = search_flights(query)
    return {
        "flight_results" : flight_results,
        "llm_calls" : state.get("llm_calls",0) + 1 
    }

def hotel_agent(state: TravelState) : 
    query = f"Best hotels for {state['user_query']}"
    hotel_results = tavily_search(query)

    return {
        "hotel_results" : hotel_results, 
        "llm_calls" : state.get("llm_calls",0) + 1 
    }

def itinerary_agent(state: TravelState) : 
    prompt = f"""
    Create a travel itinerary.
    User Query:
    {state['user_query']}

    Flight Results:
    {state['flight_results']}

    Hotel Results:
    {state['hotel_results']}
    
    """

    response = llm.invoke([
            SystemMessage("You are an expert travel planner"),
            HumanMessage(prompt)
        ])

    return {
        "itinerary" : response.content,
        "llm_calls" : state.get("llm_calls",0) + 1
    }

def final_agent(state: TravelState):

    final_prompt = f"""
    Generate final travel response.

    Flights:
    {state['flight_results']}

    Hotels:
    {state['hotel_results']}

    Itinerary:
    {state['itinerary']}
    """

    response = llm.invoke([
        HumanMessage(final_prompt)
    ])

    return {
        "result" : response.content, 
        "llm_calls": state.get("llm_calls", 0) + 1
    }

graph = StateGraph(TravelState)

graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)

app = graph.compile()
initial_state = {
    "user_query" : "MUMBAI TO GOA FROM 11th NOVEMBER TO 15th NOVEMBER, INTERESTED IN GOING TO : [ BEACHES, HISTORICAL MARKS, FORTS ]"
}
output_state = app.invoke(initial_state)

# Extract and print only the final response text without state metadata or encoding issues
final_result = output_state.get("result", "")
if hasattr(final_result, "content"):
    print(final_result.content)
else:
    print(final_result)
