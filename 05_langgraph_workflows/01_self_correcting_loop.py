"""
================================================================================
MODULE 05 | LESSON 01: Cyclic AI Workflows with LangGraph (Write -> Review Loop)
================================================================================
What you will learn in this file:
1. Why graphs matter: standard chains run in a straight line (A -> B -> C),
   whereas real-world AI workflows need LOOPS (Draft -> Critique -> Revise).
2. How `TypedDict` defines the shared `State` passed between every node in the graph.
3. How Conditional Edges (`add_conditional_edges`) let your code dynamically decide
   whether to finish (`END`) or loop back (`write_draft`) based on quality scores.

Prerequisites:
- Set `GROQ_API_KEY` in your `.env` file.
================================================================================
"""

from typing import TypedDict                              # Defines a dictionary with fixed keys and types
import dotenv                                               # Loads `.env` variables
from langchain_groq import ChatGroq                         # Groq LLM integration
from langgraph.graph import START, END, StateGraph          # Core LangGraph building blocks

# Load GROQ_API_KEY from `.env`
dotenv.load_dotenv()


# 1. Define the Graph State: this shared dictionary travels through every node
class ContentState(TypedDict):
    topic: str           # Input topic to write about
    draft: str           # Current version of the paragraph
    score: int           # Quality rating from 1 to 10 assigned by the reviewer
    feedback: str        # Actionable critique from the reviewer
    revision_count: int  # Safety counter so the loop cannot run forever


# Initialize our LLM
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.7)


# 2. Define Node 1: The Writer
def write_draft(state: ContentState) -> dict:
    """Generates a paragraph on `topic`, incorporating `feedback` if this is a revision."""
    prompt = f"Write a short paragraph about: {state['topic']}"

    # On revisions (iteration 2+), append the reviewer's critique so the LLM improves its draft
    if state.get("feedback"):
        prompt += f"

Previous feedback to address: {state['feedback']}"

    response = llm.invoke(prompt)
    new_revision_count = state.get("revision_count", 0) + 1
    print(f"--- [Node: write_draft] Completed draft #{new_revision_count} ---")

    # Return only the state keys this node modifies; LangGraph merges them into `ContentState`
    return {
        "draft": response.content,
        "revision_count": new_revision_count,
    }


# 3. Define Node 2: The Strict Reviewer
def review_draft(state: ContentState) -> dict:
    """Evaluates the current draft from 1-10 and returns a numeric score + one-sentence feedback."""
    prompt = f"""Rate this paragraph from 1-10 and give one sentence of feedback. Be extremely strict.
Paragraph: {state['draft']}

Respond in exactly this format:
Score: <number>
Feedback: <text>"""

    response = llm.invoke(prompt)
    text = response.content

    # Parse the structured lines returned by the LLM
    score_line = [line for line in text.split("
") if line.startswith("Score:")][0]
    feedback_line = [line for line in text.split("
") if line.startswith("Feedback:")][0]

    score = int(score_line.replace("Score:", "").strip())
    feedback = feedback_line.replace("Feedback:", "").strip()

    print(f"--- [Node: review_draft] Score: {score}/10 | Feedback: {feedback} ---")

    return {"score": score, "feedback": feedback}


# 4. Define the Conditional Router
def should_revise(state: ContentState) -> str:
    """Decides the next node after `review_draft`: either `END` or loop back to `write_draft`."""
    # Stop early if the draft achieved a perfect score of 10
    if state["score"] >= 10:
        return END

    # Stop after 3 attempts to avoid infinite loops and runaway API costs
    if state["revision_count"] >= 3:
        return END

    # Otherwise, route back to `write_draft` for another revision!
    return "write_draft"


def main():
    # 5. Assemble the StateGraph
    builder = StateGraph(ContentState)

    # Register nodes (each function becomes a step in the workflow)
    builder.add_node("write_draft", write_draft)
    builder.add_node("review_draft", review_draft)

    # Define edges (the flow of execution)
    builder.add_edge(START, "write_draft")                    # Always start by writing a draft
    builder.add_edge("write_draft", "review_draft")           # Always review after writing
    builder.add_conditional_edges("review_draft", should_revise)  # Branch dynamically after reviewing

    # Compile the builder into an executable graph
    graph = builder.compile()

    # Run the workflow from start to finish with initial state values
    result = graph.invoke(
        {
            "topic": "why sleep matters for learning",
            "draft": "",
            "feedback": "",
            "score": 0,
            "revision_count": 0,
        }
    )

    print(f"
Final draft after {result['revision_count']} revision(s):
")
    print(result["draft"])
    print(f"
Final Score: {result['score']}/10")


if __name__ == "__main__":
    main()
