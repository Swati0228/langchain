"""
Currency Conversion Tool using LangChain Tools + Free Exchange Rate API
API: https://open.er-api.com (no API key required)

Steps:
1. Define a @tool that fetches live exchange rates
2. Create a LangChain agent that uses the tool
3. Ask questions in natural language like:
   "Convert 100 USD to INR"
"""

import requests
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# ─── Load environment variables (.env file) ──────────────────────────────────
load_dotenv()


# ─── STEP 1: Define the Currency Conversion Tool ─────────────────────────────
@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """
    Converts an amount from one currency to another using live exchange rates.

    Args:
        amount: The amount of money to convert (e.g. 100)
        from_currency: The source currency code (e.g. 'USD', 'EUR', 'INR')
        to_currency: The target currency code (e.g. 'INR', 'GBP', 'JPY')

    Returns:
        A string with the converted amount and exchange rate.
    """
    from_currency = from_currency.upper().strip()
    to_currency = to_currency.upper().strip()

    # Fetch live rates from free API (no key needed)
    url = f"https://open.er-api.com/v6/latest/{from_currency}"
    response = requests.get(url)

    if response.status_code != 200:
        return f"Error: Could not fetch exchange rates (HTTP {response.status_code})"

    data = response.json()

    if data.get("result") != "success":
        return f"Error: API returned failure – {data.get('error-type', 'Unknown error')}"

    rates = data.get("rates", {})

    if to_currency not in rates:
        return f"Error: Currency '{to_currency}' not found. Please use a valid 3-letter currency code."

    rate = rates[to_currency]
    converted = amount * rate

    return (
        f"{amount} {from_currency} = {converted:,.2f} {to_currency}\n"
        f"(Exchange rate: 1 {from_currency} = {rate} {to_currency})"
    )


# ─── STEP 2: Get supported currencies ────────────────────────────────────────
@tool
def get_supported_currencies() -> str:
    """
    Returns a list of all supported currency codes available for conversion.
    Use this when the user asks what currencies are supported.
    """
    url = "https://open.er-api.com/v6/latest/USD"
    response = requests.get(url)

    if response.status_code != 200:
        return "Error: Could not fetch supported currencies."

    data = response.json()
    currencies = sorted(data.get("rates", {}).keys())
    return f"Supported currencies ({len(currencies)} total):\n" + ", ".join(currencies)


# ─── STEP 3: Set up the LangChain Agent ──────────────────────────────────────
tools = [convert_currency, get_supported_currencies]

# Use gpt-4o-mini (affordable and capable)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# System prompt for the agent
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful currency conversion assistant.
    
You have access to real-time exchange rate tools.
When a user asks to convert currency, extract:
- The amount (number)
- The source currency (3-letter code like USD, EUR, INR)
- The target currency (3-letter code like GBP, JPY, AUD)

Always use the convert_currency tool to get accurate live rates.
If the user doesn't know the currency code, help them figure it out."""),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# Create agent
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)


# ─── STEP 4: Run the tool ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("   💱 Currency Conversion Tool (LangChain)")
    print("=" * 50)
    print("Type your question in plain English.")
    print("Examples:")
    print("  - Convert 500 USD to INR")
    print("  - How much is 1000 EUR in Japanese Yen?")
    print("  - What currencies are supported?")
    print("  - Type 'exit' to quit")
    print("=" * 50)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye! 👋")
            break
        if not user_input:
            continue

        result = agent_executor.invoke({"input": user_input})
        print(f"\n💱 Result: {result['output']}")

