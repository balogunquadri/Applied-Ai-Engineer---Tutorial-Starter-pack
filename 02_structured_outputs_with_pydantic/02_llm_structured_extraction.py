"""
================================================================================
MODULE 02 | LESSON 02: Extracting Structured JSON from Unstructured Text
================================================================================
What you will learn in this file:
1. How to force an LLM to return a guaranteed Pydantic object instead of free-form text.
2. How `.with_structured_output(..., method="json_schema")` works under the hood.
3. Why `Field(description=...)` acts as prompt engineering for every single JSON key.

Prerequisites:
- Set `GROQ_API_KEY` in your `.env` file.
================================================================================
"""

import dotenv                                   # Loads environment variables from `.env`
from langchain_groq import ChatGroq             # LangChain wrapper for Groq-hosted LLMs
from pydantic import BaseModel, Field           # Used to define the exact output schema we want

# Load GROQ_API_KEY from `.env`
dotenv.load_dotenv()


# 1. Define the exact data structure we want the LLM to extract from raw text
class UserProfile(BaseModel):
    name: str = Field(description="The full name of the person")
    age: int = Field(description="The person's age (calculate from birth date if needed)")
    companies: list[str] = Field(description="Companies founded, led, or associated with the person")
    net_worth: str = Field(description="The person's estimated net worth")


class ExtractionAgent:
    """Uses an LLM configured with JSON Schema enforcement to extract structured records."""

    def __init__(self):
        # Use a very low temperature (0.1) because extraction requires accuracy, not creativity
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.1)

    def extract_profile(self, biography_text: str) -> UserProfile:
        # Bind our Pydantic schema to the LLM.
        # `method="json_schema"` instructs the API to constrain output tokens to match `UserProfile`.
        structured_llm = self.llm.with_structured_output(UserProfile, method="json_schema")

        # Invoke the model—the return value is an actual `UserProfile` Python instance!
        response = structured_llm.invoke(biography_text)
        return response


def main():
    sample_bio = (
        "Elon Reeve Musk (born June 28, 1971) is a businessman and former public official "
        "who is the CEO and largest shareholder of Tesla and SpaceX. Musk has been the wealthiest "
        "person in the world since 2025, and briefly became the only trillionaire (in terms of US dollars) "
        "in June 2026; as of August 14, 2026, Forbes estimates his net worth to be US$864 billion."
    )

    agent = ExtractionAgent()
    profile = agent.extract_profile(sample_bio)

    # Because `profile` is a validated Pydantic object, we can access attributes with dot notation
    print("Extracted Pydantic Object:", profile)
    print(f"Name      : {profile.name}")
    print(f"Companies : {', '.join(profile.companies)}")
    print(f"Net Worth : {profile.net_worth}")


if __name__ == "__main__":
    main()
