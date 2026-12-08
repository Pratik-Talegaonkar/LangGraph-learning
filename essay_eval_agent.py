from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import operator

load_dotenv()
model = ChatGroq(model = 'openai/gpt-oss-20b')

class EvalSchema(BaseModel) :
    feedback : str = Field(description='Detailed feed back for the essay')
    score : int = Field(description='Score the essay out of 10', ge=0, le=10)

StructeredOutputModel = model.with_structured_output(EvalSchema)
essay = """The Rise of Artificial Intelligence in India: Shaping a Digital Superpower
India has emerged as a primary frontier for Artificial Intelligence (AI), transitioning from a global back-office into a powerhouse of tech innovation. This rapid rise supports the nation's ambitious "Viksit Bharat" vision to become a fully developed technology leader by 2047.
This transformation is driven by three core pillars:
• Government-backed initiatives like the ₹10,300 crore IndiaAI Mission and the integration of AI into Digital Public Infrastructure (Aadhaar, UPI).
• Homegrown language models like Bhashini and Sarvam-1 that cater to India's vast linguistic diversity.
• Surging investments exceeding $4 billion annually from global giants alongside rising local startups like Krutrim.
Unlike Western nations focused primarily on corporate efficiency, India leverages AI for grassroots socio-economic inclusion. In healthcare, platforms like Qure.ai provide remote diagnostics, while NITI Aayog drives precision farming in agriculture. AI also personalizes public education and streamlines governance, notably managing logistics during massive cultural events like the Mahakumbh.
However, challenges remain. While India boasts 16% of the global AI talent pool, it faces a structural brain drain and holds less than 1% of global AI patents. The nation must also navigate data privacy risks, deepfakes, and workforce disruptions through frameworks like the Digital Personal Data Protection Act.
Ultimately, India’s unique data scale and focus on inclusive technology provide a blueprint for the developing world, positioning the country to become an indispensable global AI leader."""

#prompt = f"Evaluate the language quality of the following essay and provide a feedback and assign a score out of 10 \n{essay}"

#result = StructeredOutputModel.invoke(prompt)
#print(f"Score: {result.score}")
#print(f"Feedback: {result.feedback}")

class UPSCState : 
    essay: str
    lang_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    indiv_scores: Annotated[list[int], operator.add]
    avg_score: int 

def lang(state: UPSCState) :
    prompt = f"Evaluate the language quality of the following essay and provide a feedback and assign a score out of 10\n{state['essay']}"
    result = StructeredOutputModel.invoke(prompt)

    return {
        'lang_feedback': result.feedback,
        'indiv_scores': [result.score]
    }

def clarity(state: UPSCState) :
    prompt = f"Evaluate the clarity of thought quality of the following essay and provide a feedback and assign a score out of 10\n{state['essay']}"
    result = StructeredOutputModel.invoke(prompt)

    return {
        'clarity_feedback': result.feedback,
        'indiv_scores': [result.score]
    }

def analysis(state: UPSCState) :
    prompt = f"Evaluate the depth of analysis of the following essay and provide a feedback and assign a score out of 10\n{state['essay']}"
    result = StructeredOutputModel.invoke(prompt)

    return {
        'analysis_feedback': result.feedback,
        'indiv_scores': [result.score]
    }

def final_eval(state: UPSCState) :
    prompt = f"based on the following feedbacks create a summarized feedback\nlanguage feedback {state['lang_feedback']}\nanalysis feedback {state['analysis_feedback']}\nclarity feedback {state['clarity_feedback']}"
    final_feedback = model.invoke(prompt).content
    average = int(sum(state['indiv_scores'])/3)
    return {
        'overall_feedback': final_feedback, 
        'avg_score': average
    }

# Declare Graph
graph = StateGraph(UPSCState)

# Add Nodes- 
graph.add_node('lang',lang)
graph.add_node('clarity',clarity)
graph.add_node('analysis',analysis)
graph.add_node('final',final_eval)

# Add Edges-
graph.add_edge(START,'lang')
graph.add_edge(START,'clarity')
graph.add_edge(START,'analysis')
graph.add_edge('lang','final')
graph.add_edge('clarity','final')
graph.add_edge('analysis','final')
graph.add_edge('final',END)

agent = graph.compile()
initial_state = {
    'essay': essay    
}

print(agent.invoke(initial_state))