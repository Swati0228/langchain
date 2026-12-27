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
