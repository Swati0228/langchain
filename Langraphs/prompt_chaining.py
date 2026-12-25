from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

# Load API keys from .env
load_dotenv()

# Initialize the LLM
model = ChatOpenAI(model="gpt-4o-mini")


# Step 1: Define the State
class BlogState(TypedDict):
    title: str
    outline: str
    content: str


# Step 2: Define the Node Functions
def create_outline(state: BlogState) -> BlogState:
    # Fetch title
    title = state["title"]

    # Call LLM to generate outline
    prompt = f"Generate a detailed outline for a blog on the topic - {title}"
    outline = model.invoke(prompt).content

    # Update state
    state["outline"] = outline

    return state


def create_blog(state: BlogState) -> BlogState:
    # Fetch title and outline
    title = state["title"]
    outline = state["outline"]

    # Call LLM to write the full blog using the outline
    prompt = f"Write a detailed blog on the title - {title} using the following outline:\n{outline}"
    content = model.invoke(prompt).content

    # Update state
    state["content"] = content

    return state


# Step 3: Build the Graph (add nodes and edges)
graph = StateGraph(BlogState)

# Add nodes
graph.add_node("create_outline", create_outline)
graph.add_node("create_blog", create_blog)

# Add edges
graph.add_edge(START, "create_outline")
graph.add_edge("create_outline", "create_blog")
graph.add_edge("create_blog", END)

# Step 4: Compile the Graph
workflow = graph.compile()

# Step 5: Execute (Invoke) the Graph
initial_state = {
    "title": "Rise of AI in India",
}

final_state = workflow.invoke(initial_state)

print("=== OUTLINE ===")
print(final_state["outline"])

print("\n=== BLOG CONTENT ===")
print(final_state["content"])
