from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# define state of the graph
class BMIstate(TypedDict) :
    weight_kg : float
    height_m : float
    bmi : float

def calculate_bmi(state: BMIstate) -> BMIstate:
    weight = state['weight_kg']
    height = state['height_m']

    bmi = weight/(height ** 2)

    state['bmi'] = round(bmi, 2)

    return state


# define your graph
graph = StateGraph(BMIstate)

# define nodes of the graph
graph.add_node('calculate_bmi', calculate_bmi)

# define edges of the graph
graph.add_edge(START,'calculate_bmi')
graph.add_edge('calculate_bmi',END)

# compile the graph
workflow = graph.compile()

# execute the graph
initial_state = {'weight_kg':80, 'height_m':1.73}
output_state = workflow.invoke(initial_state)
print(output_state)