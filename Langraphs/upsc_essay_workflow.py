import operator
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

# Load API keys from .env
load_dotenv()

# Initialize the LLM
model = ChatOpenAI(model="gpt-4o-mini")


# Step 1A: Define Structured Output Schema for each parallel evaluator
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed feedback for the essay")
    score: int = Field(description="Score out of 10", ge=0, le=10)


structured_model = model.with_structured_output(EvaluationSchema)


# Step 1B: Define the Graph State
class UPSCState(TypedDict):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[list[int], operator.add]
    avg_score: float


# Step 2: Define the Node Functions
def evaluate_language(state: UPSCState) -> dict:
    prompt = (
        f"Evaluate the language quality of the following essay and provide "
        f"feedback and assign a score out of 10:\n\n{state['essay']}"
    )
    output = structured_model.invoke(prompt)
    return {
        "language_feedback": output.feedback,
        "individual_scores": [output.score],
    }


def evaluate_analysis(state: UPSCState) -> dict:
    prompt = (
        f"Evaluate the depth of analysis of the following essay and provide "
        f"feedback and assign a score out of 10:\n\n{state['essay']}"
    )
    output = structured_model.invoke(prompt)
    return {
        "analysis_feedback": output.feedback,
        "individual_scores": [output.score],
    }


def evaluate_thought(state: UPSCState) -> dict:
    prompt = (
        f"Evaluate the clarity of thought of the following essay and provide "
        f"feedback and assign a score out of 10:\n\n{state['essay']}"
    )
    output = structured_model.invoke(prompt)
    return {
        "clarity_feedback": output.feedback,
        "individual_scores": [output.score],
    }


def final_evaluation(state: UPSCState) -> dict:
    # Summarized feedback using the 3 individual feedbacks
    prompt = (
        "Based on the following feedbacks, create a summarized overall feedback:\n\n"
        f"Language feedback - {state['language_feedback']}\n\n"
        f"Depth of analysis feedback - {state['analysis_feedback']}\n\n"
        f"Clarity of thought feedback - {state['clarity_feedback']}"
    )
    overall_feedback = model.invoke(prompt).content

    # Average score across all 3 evaluators
    avg_score = round(sum(state["individual_scores"]) / len(state["individual_scores"]), 2)

    return {
        "overall_feedback": overall_feedback,
        "avg_score": avg_score,
    }


# Step 3: Build the Graph (add nodes and parallel edges)
graph = StateGraph(UPSCState)

# Add nodes
graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_thought", evaluate_thought)
graph.add_node("final_evaluation", final_evaluation)

# Add parallel edges (fan-out from START)
graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_thought")

# Merge edges (fan-in to final_evaluation)
graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_thought", "final_evaluation")

# Final edge to END
graph.add_edge("final_evaluation", END)

# Step 4: Compile the Graph
workflow = graph.compile()

# Step 5: Execute (Invoke) the Graph
essay = """
India in the Age of AI

As the world enters a transformative era defined by artificial intelligence (AI),
India stands at a critical juncture — one where it can either emerge as a global
leader in AI innovation or risk falling behind in the technology race.

India's strongest asset is its vast pool of engineering and STEM talent, combined
with a thriving digital public infrastructure such as UPI and Aadhaar. These
foundations give India a unique opportunity to deploy AI at population scale
across healthcare, agriculture, education, and governance.

However, significant challenges remain. Computing infrastructure, access to
high-quality datasets in regional languages, and reskilling the workforce for
automation-driven disruption require urgent policy focus. Investments under
initiatives like the IndiaAI Mission are encouraging, but sustained collaboration
between government, academia, and private industry will be essential.

In conclusion, India's success in the age of AI will depend not only on building
cutting-edge models, but on ensuring ethical, inclusive, and human-centric
adoption that empowers every citizen.
""".strip()

initial_state = {
    "essay": essay,
}

final_state = workflow.invoke(initial_state)

print("=== INDIVIDUAL SCORES ===")
print(final_state["individual_scores"])

print("\n=== AVERAGE SCORE ===")
print(final_state["avg_score"])

print("\n=== OVERALL FEEDBACK ===")
print(final_state["overall_feedback"])
