from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# Step 1: Define the State
class BMIState(TypedDict):
    weight_kg: float
    height_m: float
    bmi: float
    category: str


# Step 2: Define the Node Functions
def calculate_bmi(state: BMIState) -> BMIState:
    weight = state["weight_kg"]
    height = state["height_m"]

    bmi = round(weight / (height ** 2), 2)
    state["bmi"] = bmi

    return state


def label_bmi(state: BMIState) -> BMIState:
    bmi = state["bmi"]

    if bmi < 18.5:
        state["category"] = "Underweight"
    elif bmi < 25:
        state["category"] = "Normal"
    elif bmi < 30:
        state["category"] = "Overweight"
    else:
        state["category"] = "Obese"

    return state


# Step 3: Build the Graph (add nodes and edges)
graph = StateGraph(BMIState)

# Add nodes
graph.add_node("calculate_bmi", calculate_bmi)
graph.add_node("label_bmi", label_bmi)

# Add edges
graph.add_edge(START, "calculate_bmi")
graph.add_edge("calculate_bmi", "label_bmi")
graph.add_edge("label_bmi", END)

# Step 4: Compile the Graph
workflow = graph.compile()

# Step 5: Execute (Invoke) the Graph
initial_state = {
    "weight_kg": 90,
    "height_m": 1.75,
}

final_state = workflow.invoke(initial_state)
print(final_state)
