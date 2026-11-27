"""
================================================================================
MODULE 04 | LESSON 02: Persistent Database Memory & Multi-Session Threads
================================================================================
What you will learn in this file:
1. Why in-memory Python lists (`self.messages = []`) aren't enough in production:
   if your server restarts, all user conversations are lost!
2. How LangGraph Checkpointers (`PostgresSaver`) automatically save and load
   conversation state in a real PostgreSQL database keyed by `thread_id`.
3. How `SummarizationMiddleware` automatically summarizes old messages once token
   count crosses a threshold (`max_tokens_before_summary=500`).
4. How to switch between two independent user sessions (`session_1` and `session_2`) live!

Prerequisites:
- Set `GROQ_API_KEY` in your `.env` file.
- A running PostgreSQL instance and `DATABASE_URL` in `.env`, e.g.:
  `DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ai_course_db`
================================================================================
"""

import os                                                       # Reads DATABASE_URL from environment
import dotenv                                                   # Loads `.env` file
from langchain_groq import ChatGroq                             # Groq LLM integration
from langchain_core.messages import HumanMessage                # Represents user input messages
from langchain.agents import create_agent                       # Agent constructor supporting checkpointers & middleware
from langchain.agents.middleware import SummarizationMiddleware # Built-in middleware for automatic history compression
from langgraph.checkpoint.postgres import PostgresSaver         # Persists agent state to PostgreSQL

# Load environment variables from `.env`
dotenv.load_dotenv()


class PersistentAgent:
    """An agent whose conversation memory is stored in PostgreSQL and isolated per `thread_id`."""

    def __init__(self, checkpointer):
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.5)

        # Create an agent wired with:
        # 1. `checkpointer`: automatically loads/saves state to Postgres on every turn.
        # 2. `middleware`: automatically summarizes messages when history exceeds 500 tokens,
        #    keeping the 5 most recent messages intact.
        self.agent = create_agent(
            model=self.llm,
            system_prompt="Give short answers.",
            tools=[],
            checkpointer=checkpointer,
            middleware=[
                SummarizationMiddleware(
                    model=self.llm,
                    max_tokens_before_summary=500,
                    messages_to_keep=5,
                )
            ],
        )

    def chat_loop(self):
        """Interactive loop demonstrating switching between two persistent database threads."""
        active_session = "session_1"
        print(f"Started in '{active_session}'. Type 'ch' to switch sessions or 'q' to quit.")

        while True:
            user_input = input(f'
[{active_session}] Ask something ("ch" to switch, "q" to quit): ').strip()

            if user_input.lower() == "q":
                print("Good Luck!")
                break

            # Toggle between `session_1` and `session_2` to prove each thread has isolated memory
            if user_input.lower() == "ch":
                active_session = "session_2" if active_session == "session_1" else "session_1"
                print(f"Switched active thread to '{active_session}'.")
                continue

            if not user_input:
                continue

            # Pass `thread_id` inside `configurable` so Postgres knows which conversation to load/update
            config = {"configurable": {"thread_id": active_session}}

            # Notice we only pass the NEW `HumanMessage`! The checkpointer automatically fetches prior messages.
            response = self.agent.invoke({"messages": HumanMessage(user_input)}, config)

            print(response["messages"][-1].content)

        # Inspect the full persisted state stored in PostgreSQL for the final active session
        messages_config = {"configurable": {"thread_id": active_session}}
        state = self.agent.get_state(messages_config)
        print(f"
Saved messages in '{active_session}':")
        print(state.values.get("messages", []))


def main():
    # Read the PostgreSQL connection string from `.env`
    db_uri = os.environ["DATABASE_URL"]

    # Open a connection pool to Postgres and ensure checkpoint tables exist (`checkpointer.setup()`)
    with PostgresSaver.from_conn_string(db_uri) as checkpointer:
        checkpointer.setup()
        agent = PersistentAgent(checkpointer)
        agent.chat_loop()


if __name__ == "__main__":
    main()
