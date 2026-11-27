"""
================================================================================
MODULE 02 | LESSON 01: Data Validation Basics with Pydantic
================================================================================
What you will learn in this file:
1. Why AI engineers rely on Pydantic: LLMs output messy text, whereas software
   needs strict, predictable data types (strings, integers, lists).
2. How `BaseModel` defines a data schema and automatically validates/converts types.
3. How `Field(description=...)` attaches metadata that LLMs later read to understand
   what each field means.

Prerequisites:
- None! Pure Python + Pydantic.
================================================================================
"""

from pydantic import BaseModel, Field, ValidationError  # Core Pydantic classes for schemas and error handling


# Define a schema by subclassing `BaseModel`
class User(BaseModel):
    # `Field(...)` lets us attach human-readable descriptions and examples
    name: str = Field(description="The user's full name", examples=["Alice", "Ali"])
    age: int = Field(description="The user's age in years", ge=0)  # `ge=0` enforces age >= 0


def main():
    # Example 1: Automatic Type Coercion
    # Notice `age` is passed as the string `'25'`, and `id` is an extra field not in `User`.
    # Pydantic automatically converts `'25'` -> integer `25` and ignores undeclared fields by default.
    user = User(
        id="1",
        name="Alice",
        age="25",
    )

    print("Valid User object:", user)
    print("Type of user.age :", type(user.age))  # <class 'int'>
    print("As Python dict   :", user.model_dump())

    # Example 2: Catching Invalid Data
    # If an LLM outputs `"twenty-five"` where an `int` is required, Pydantic raises a clear error.
    try:
        User(name="Bob", age="not-a-number")
    except ValidationError as exc:
        print("
Caught expected validation error for invalid age:")
        print(exc.errors()[0]["msg"])


if __name__ == "__main__":
    main()
