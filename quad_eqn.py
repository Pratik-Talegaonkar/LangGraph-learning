from typing import TypedDict, Literal
from langgraph.graph import START, END, StateGraph


class quad_eqn_state(TypedDict) :
    a : float
    b : float 
    c : float
    eqn : str
    disc : float
    result : str

def show_eqn(state: quad_eqn_state) :
    equation = f'{state["a"]}x2 + {state["b"]}x + {state["c"]} = 0'
    return {'eqn': equation}

def calc_disc(state: quad_eqn_state) :
    disc = state["b"]**2 - 4*state["a"]*state["c"]
    return {'disc':disc} 

def real_roots(state: quad_eqn_state) :
    root1 = (-state["b"] + state["disc"])/(4*state["a"])
    root2 = (-state["b"] - state["disc"])/(4*state["a"])
    re = f"The roots are {root1} and {root2}"
    return {'result': re}

def same_roots(state: quad_eqn_state) :
    root = -state["b"]/(4*state["a"])
    re = f"The only real root is {root}"
    return {'result': re}

def no_real_root(state: quad_eqn_state) : 
    return {'result': "No real roots"}

def condition(state: quad_eqn_state) -> Literal["real_roots", "same_roots", "no_real_root"] :
    if state["disc"] > 0 :
        return "real_roots"
    elif state["disc"] == 0 :
        return "same_roots"
    else :
        return "no_real_root"

graph = StateGraph(quad_eqn_state)

# Add all the nodes
graph.add_node("show_eqn",show_eqn)
graph.add_node("calc_disc",calc_disc)
graph.add_node("real_roots",real_roots)
graph.add_node("same_roots",same_roots)
graph.add_node("no_real_root",no_real_root)

# Add the edges 
graph.add_edge(START,"show_eqn")
graph.add_edge("show_eqn","calc_disc")
graph.add_conditional_edges("calc_disc",condition)
graph.add_edge("same_roots",END)
graph.add_edge("real_roots",END)
graph.add_edge("no_real_root",END)

workflow = graph.compile()
initial_state = {
    'a': 1.0,
    'b': 6.0,
    'c': 8.0
}

output = workflow.invoke(initial_state)
print(output)