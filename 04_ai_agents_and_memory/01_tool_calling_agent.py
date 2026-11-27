"""
================================================================================
MODULE 04 | LESSON 01: Building Your First Tool-Calling AI Agent
================================================================================
What you will learn in this file:
1. The difference between a plain LLM and an Agent: an Agent can decide WHEN to
   call external Python functions ("tools") to gather live data or take actions.
2. How to write a custom Python tool (the docstring tells the LLM what the tool does!).
3. How to combine a custom tool (`get_weather`) with a real web search tool (`TavilySearch`).

Prerequisites:
- Set `GROQ_API_KEY` in your `.env` file.
- Set `TAVILY_API_KEY` in your `.env` file (free tier at https://app.tavily.com).
================================================================================
"""

import dotenv                                                   # Loads `.env` secrets
from langchain_groq import ChatGroq                             # Groq LLM integration
from langchain_core.messages import SystemMessage, HumanMessage # Structured LangChain message types
from langchain.agents import create_agent                       # Helper that wires an LLM + tools into a ReAct loop
from langchain_tavily import TavilySearch                       # Pre-built web search tool for AI agents

# Load GROQ_API_KEY and TAVILY_API_KEY from `.env`
dotenv.load_dotenv()

# Initialize the Tavily web search tool (returns top 1 web result per search to keep context concise)
search_tool = TavilySearch(max_results=1)


def get_weather(city: str) -> dict:
    """Get the current weather of a city.

    Args:
        city: The name of the city to check weather for.
    """
    # Note: This is a mock/stub function for learning purposes.
    # In production, you would call a real weather API inside this function!
    # Crucially, the LLM reads the function name, type hints, and docstring above
    # to decide when and how to call `get_weather`.
    return {"city": city, "weather": "sunny, 22C"}


class ToolAgent:
    """An AI agent equipped with both a custom local tool and live web search."""

    def __init__(self):
        # Initialize the reasoning model
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.5)

        # Maintain conversation history across turns using LangChain message objects
        self.messages = [
            SystemMessage(
                "Answer the given questions, and use the provided tools whenever needed. Provide concise answers."
            )
        ]

        # Build the agent graph by giving the LLM access to our list of tools
        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool],
        )

    def chat_loop(self):
        """Interactive terminal loop where the agent can call tools before answering."""
        while True:
            user_input = input('
Ask something (type "q" to terminate): ').strip()

            if user_input.lower() == "q":
                print("Good Luck!")
                break

            if not user_input:
                continue

            # Add the user's message to our running history
            self.messages.append(HumanMessage(user_input))

            # Invoke the agent:
            # Behind the scenes, the agent may call `get_weather` or `TavilySearch`,
            # read the tool output, and then synthesize a final natural-language answer.
            response = self.agent.invoke({"messages": self.messages})

            # `response["messages"]` contains the full trace (human, tool calls, tool results, final AI message).
            # We append the final AI message (`[-1]`) to keep our history up to date.
            final_ai_message = response["messages"][-1]
            self.messages.append(final_ai_message)
            print(final_ai_message.content)


def main():
    agent = ToolAgent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
