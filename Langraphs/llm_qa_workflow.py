from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

# Load API keys from .env
load_dotenv()

# Initialize the LLM
model = ChatOpenAI(model="gpt-4o-mini")


# Step 1: Define the State
class LLMState(TypedDict):
    question: str
    answer: str


# Step 2: Define the Node Function
def llm_qa(state: LLMState) -> LLMState:
    # Extract the question from state
    question = state["question"]

    # Form a prompt
    prompt = f"Answer the following question clearly and concisely:\n{question}"

    # Call the LLM
    answer = model.invoke(prompt).content

    # Update the answer in state
    state["answer"] = answer

    return state


# Step 3: Build the Graph (add nodes and edges)
graph = StateGraph(LLMState)

# Add node
graph.add_node("llm_qa", llm_qa)

# Add edges
graph.add_edge(START, "llm_qa")
graph.add_edge("llm_qa", END)
