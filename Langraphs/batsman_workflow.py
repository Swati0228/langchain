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


# Step 2: Define the Node Functions
def calculate_sr(state: BatsmanState) -> dict:
    sr = round((state["runs"] / state["balls"]) * 100, 2)
    return {"sr": sr}


def calculate_bpb(state: BatsmanState) -> dict:
    bpb = round(state["balls"] / (state["fours"] + state["sixes"]), 2)
    return {"bpb": bpb}


def calculate_boundary_percent(state: BatsmanState) -> dict:
    boundary_runs = (state["fours"] * 4) + (state["sixes"] * 6)
    boundary_percent = round((boundary_runs / state["runs"]) * 100, 2)
    return {"boundary_percent": boundary_percent}


def summary(state: BatsmanState) -> dict:
    summary_text = f"""
Strike Rate - {state["sr"]}
Balls per boundary - {state["bpb"]}
Boundary percent - {state["boundary_percent"]}%
""".strip()
    return {"summary": summary_text}


# Step 3: Build the Graph (add nodes and parallel edges)
graph = StateGraph(BatsmanState)

# Add nodes
graph.add_node("calculate_sr", calculate_sr)
graph.add_node("calculate_bpb", calculate_bpb)
graph.add_node("calculate_boundary_percent", calculate_boundary_percent)
graph.add_node("summary", summary)

# Add parallel edges (fan-out from START)
graph.add_edge(START, "calculate_sr")
graph.add_edge(START, "calculate_bpb")
graph.add_edge(START, "calculate_boundary_percent")

# Merge edges (fan-in to summary)
graph.add_edge("calculate_sr", "summary")
graph.add_edge("calculate_bpb", "summary")
graph.add_edge("calculate_boundary_percent", "summary")

# Final edge to END
graph.add_edge("summary", END)

# Step 4: Compile the Graph
workflow = graph.compile()

# Step 5: Execute (Invoke) the Graph
initial_state = {
    "runs": 100,
    "balls": 50,
    "fours": 6,
    "sixes": 4,
}

final_state = workflow.invoke(initial_state)

print(final_state)
print("\n=== SUMMARY ===")
print(final_state["summary"])
