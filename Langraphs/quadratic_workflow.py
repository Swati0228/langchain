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
