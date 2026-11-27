"""
================================================================================
MODULE 04 | LESSON 03: Multi-Agent Supervisor Architecture
================================================================================
What you will learn in this file:
1. Why split one giant prompt into multiple specialized sub-agents: smaller, focused
   agents with dedicated tools are more reliable and easier to maintain.
2. The "Supervisor / Agent-as-a-Tool" pattern:
   - `fruit_agent` only knows about fruits and has `fruit_info`.
   - `veggie_agent` only knows about vegetables and has `veggie_info`.
   - `main_agent` (the Supervisor) delegates user questions to the right specialist!

Prerequisites:
- Set `GROQ_API_KEY` in your `.env` file.
================================================================================
"""

import dotenv                               # Loads `.env` variables
from langchain_groq import ChatGroq         # Groq LLM integration
from langchain.agents import create_agent   # Creates specialist and supervisor agents

# Load GROQ_API_KEY from `.env`
dotenv.load_dotenv()

# Use a low temperature (0.2) for reliable routing and factual tool lookups
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)


# ------------------------------------------------------------------------------
# STEP 1: Define low-level domain tools (mock databases)
# ------------------------------------------------------------------------------
def fruit_info(fruit_name: str) -> str:
    """Look up botanical and nutritional facts about a fruit."""
    facts = {
        "tomato": (
            "Botanically a fruit (it develops from a flower and has seeds), "
            "but commonly treated as a vegetable in cooking."
        ),
        "apple": "A pome fruit, related to roses. High in fiber and vitamin C.",
    }
    return facts.get(fruit_name.lower(), f"No specific info found for {fruit_name}.")


def veggie_info(veggie_name: str) -> str:
    """Look up culinary and nutritional facts about a vegetable."""
    facts = {
        "carrot": "A root vegetable, high in beta-carotene (vitamin A).",
        "potato": "A starchy tuber vegetable, a staple food in many cuisines.",
    }
    return facts.get(veggie_name.lower(), f"No specific info found for {veggie_name}.")


# ------------------------------------------------------------------------------
# STEP 2: Create specialized sub-agents, each with its own tools and system prompt
# ------------------------------------------------------------------------------
fruit_agent = create_agent(
    model=llm,
    tools=[fruit_info],
    system_prompt="You are a fruit expert. Respond in one sentence.",
)

veggie_agent = create_agent(
    model=llm,
    tools=[veggie_info],
    system_prompt="You are a veggie expert. Respond in one sentence.",
)


# ------------------------------------------------------------------------------
# STEP 3: Wrap each specialist agent inside a Python function so the Supervisor
#         can call them just like regular tools!
# ------------------------------------------------------------------------------
def ask_fruit_expert(question: str) -> str:
    """Ask the fruit expert. Use for ALL fruit questions."""
    response = fruit_agent.invoke({"messages": [{"role": "user", "content": question}]})
    return response["messages"][-1].content


def ask_veggie_expert(question: str) -> str:
    """Ask the veggie expert. Use for ALL veggie questions."""
    response = veggie_agent.invoke({"messages": [{"role": "user", "content": question}]})
    return response["messages"][-1].content


# ------------------------------------------------------------------------------
# STEP 4: Create the Supervisor Agent that routes questions to the experts
# ------------------------------------------------------------------------------
main_agent = create_agent(
    model=llm,
    tools=[ask_fruit_expert, ask_veggie_expert],
    system_prompt=(
        "You have two experts: ask_fruit_expert and ask_veggie_expert. "
        "Always delegate questions to the appropriate expert."
    ),
)


def main():
    question = "Is a tomato a fruit?"
    print(f"User Question: {question}
")

    # Watch the supervisor delegate to `ask_fruit_expert`, which calls `fruit_info("tomato")`
    response = main_agent.invoke({"messages": [{"role": "user", "content": question}]})
    print("Supervisor Final Answer:")
    print(response["messages"][-1].content)


if __name__ == "__main__":
    main()
