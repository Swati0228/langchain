from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END


# Step 1: Define the State
class QuadState(TypedDict):
    a: int
    b: int
    c: int

    equation: str
    discriminant: float
    result: str


# Step 2: Define the Node Functions & Condition Router
def show_equation(state: QuadState) -> dict:
    equation = f"{state['a']}x^2 + {state['b']}x + {state['c']} = 0"
    return {"equation": equation}


def calculate_discriminant(state: QuadState) -> dict:
    discriminant = state["b"] ** 2 - (4 * state["a"] * state["c"])
    return {"discriminant": discriminant}


def real_roots(state: QuadState) -> dict:
    root1 = round((-state["b"] + state["discriminant"] ** 0.5) / (2 * state["a"]), 2)
    root2 = round((-state["b"] - state["discriminant"] ** 0.5) / (2 * state["a"]), 2)
    return {"result": f"The roots are {root1} and {root2}"}


def repeated_roots(state: QuadState) -> dict:
    root = round(-state["b"] / (2 * state["a"]), 2)
    return {"result": f"Only repeating root is {root}"}


def no_real_roots(state: QuadState) -> dict:
    return {"result": "No real roots"}


# Conditional Routing Function (returns the NEXT node name, NOT state)
def check_condition(state: QuadState) -> Literal["real_roots", "repeated_roots", "no_real_roots"]:
    if state["discriminant"] > 0:
        return "real_roots"
    elif state["discriminant"] == 0:
        return "repeated_roots"
    else:
        return "no_real_roots"


# Step 3: Build the Graph (add nodes, regular edges, and conditional edges)
graph = StateGraph(QuadState)

# Add nodes
graph.add_node("show_equation", show_equation)
graph.add_node("calculate_discriminant", calculate_discriminant)
graph.add_node("real_roots", real_roots)
graph.add_node("repeated_roots", repeated_roots)
graph.add_node("no_real_roots", no_real_roots)

# Add regular edges
graph.add_edge(START, "show_equation")
graph.add_edge("show_equation", "calculate_discriminant")

# Add conditional edges from calculate_discriminant
graph.add_conditional_edges("calculate_discriminant", check_condition)

# Connect each branch to END
graph.add_edge("real_roots", END)
graph.add_edge("repeated_roots", END)
graph.add_edge("no_real_roots", END)

# Step 4: Compile the Graph
workflow = graph.compile()

# Step 5: Execute (Invoke) the Graph for all 3 conditional branches
test_cases = [
    {"a": 4, "b": -5, "c": -4},  # d > 0 (real_roots)
    {"a": 1, "b": -2, "c": 1},   # d == 0 (repeated_roots)
    {"a": 2, "b": 4, "c": 4},    # d < 0 (no_real_roots)
]

for case in test_cases:
    final_state = workflow.invoke(case)
    print(final_state)
