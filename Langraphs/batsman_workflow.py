from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# Step 1: Define the State
class BatsmanState(TypedDict):
    runs: int
    balls: int
    fours: int
    sixes: int

    sr: float
    bpb: float
    boundary_percent: float
    summary: str
