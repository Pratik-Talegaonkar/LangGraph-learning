from langchain_groq import ChatGroq
from typing import TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

load_dotenv()
model = ChatGroq(model='openai/gpt-oss-20b')

class Review_State(TypedDict):
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str

class SentimentSchema(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description='sentiment of the review')

class DiagnosisSchema(BaseModel) :
    tone: Literal["sweet", "angry", "hurt"] = Field(description='Tone of the review')
    urgency: Literal["low", "medium", "immediate"] = Field(description='urgency of the review')
    issue_type: Literal["Support", "Performace", "UX", "other"] = Field(description='the category("Support", "Performace", "UX", "other") of the issue mentioned in the review')

structered_model = model.with_structured_output(SentimentSchema)
structered_model2 = model.with_structured_output(DiagnosisSchema)

def find_sentiment(state: Review_State) :
    prompt = f"Determine if the following response is negative or positive {state['review']}"
    sentiment = structered_model.invoke(prompt).sentiment
    return {'sentiment': sentiment}

def check_sentiment(state: Review_State) -> Literal["positive_response","run_diagnosis"] :
    if state["sentiment"] == "positive" :
        return "positive_response"
    else :
        return "run_diagnosis"

def positive_response(state: Review_State) :
    response = model.invoke(f"Write a reply for this following review\n{state['review']}").content
    return {'response': response}

def run_diagnosis(state: Review_State) :
    prompt = f"Run diagnosis on the following customer review/n{state['review']}"
    diagnosis = structered_model2.invoke(prompt)
    return {'diagnosis': diagnosis.model_dump()}

def negative_response(state: Review_State) :
    reponse = model.invoke(f"Write a reply for this following review\n{state['review']}").content
    return {'response': reponse}

graph = StateGraph(Review_State)
# Add nodes 
graph.add_node("find_sentiment", find_sentiment)
graph.add_node("positive_response", positive_response)
graph.add_node("negative_response", negative_response)
graph.add_node("run_diagnosis", run_diagnosis)

# Add Edges
graph.add_edge(START,"find_sentiment")
graph.add_conditional_edges("find_sentiment",check_sentiment)
graph.add_edge("positive_response",END)
graph.add_edge("run_diagnosis","negative_response")
graph.add_edge("negative_response",END)

workflow = graph.compile()

initial_state = {
    'review' : "The product was bad. It could have performed a lot better in my opinion. You should go shove the project into your a**"
}

output = workflow.invoke(initial_state)

print(output['review'])
print("\n")
print(output['response'])
print("\n")
print(output['diagnosis'])