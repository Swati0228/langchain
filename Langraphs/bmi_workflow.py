from typing import TypedDict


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
