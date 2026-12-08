from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class Cricket(TypedDict) :
    runs : int
    balls : int
    fours : int
    sixes : int
    sr : float
    rb : float
    bpb : float
    summary : str

def calc_sr(state: Cricket) :
    sr = (state['runs']/state['balls'])*100
    return {'sr':sr}

def calc_bpb(state: Cricket) :
    bpb = state['balls']/(state['sixes'] + state['fours'])
    return {'bpb':bpb}

def calc_rb(state: Cricket) :
    rb = (((state['fours'])*4 + (state['sixes'])*6)/state['runs'])*100
    return {'rb':rb}

def summary(state: Cricket) :
    sum = f"""Strike Rate : {state['sr']} 
Balls per boundary : {state['bpb']} 
Boundary Percent : {state['rb']}
"""
    return {'summary':sum}

#add nodes
graph = StateGraph(Cricket)
graph.add_node("calc_sr",calc_sr)
graph.add_node("calc_bpb",calc_bpb)
graph.add_node("calc_rb",calc_rb)
graph.add_node("summary",summary)

#add edges
# Start to the three values
graph.add_edge(START, "calc_sr")
graph.add_edge(START, "calc_bpb")
graph.add_edge(START, "calc_rb")

# The three values to summary
graph.add_edge("calc_sr","summary")
graph.add_edge("calc_bpb","summary")
graph.add_edge("calc_rb","summary")

# Summary to END
graph.add_edge("summary",END)


workflow = graph.compile()
initial_state = {
    "runs" : 100,
    "balls" : 50,
    "fours" : 6,
    "sixes" : 4
}

output_state = workflow.invoke(initial_state)
print(output_state['summary'])