"""
================================================================================
MODULE 01 | LESSON 01: Streaming Chatbot, Token Counting & Context Management
================================================================================
What you will learn in this file:
1. How to connect to an LLM provider (Groq) using the standard OpenAI Python SDK.
2. How LLMs maintain "memory" by sending the full conversation list on every turn.
3. How streaming works (printing words as they are generated instead of waiting).
4. How to count tokens, enforce input/budget limits, and estimate API costs.
5. How to manage long conversations using trimming and automatic summarization.

Prerequisites:
- Set `GROQ_API_KEY` in your `.env` file.
- Set `HF_TOKEN` in your `.env` file (and accept the Llama 3.1 license on Hugging Face)
  to use the exact Llama tokenizer. If not available, this script safely falls back
  to `tiktoken` so you can still run the lesson right away!
================================================================================
"""

import os                                       # Built-in module to read environment variables (like API keys)
import time                                     # Built-in module used here to add a tiny typing delay for visual effect
import dotenv                                   # Third-party library that loads key=value pairs from a `.env` file
import tiktoken                                 # Fast tokenizer library (used as a fallback if HF_TOKEN is not set)
from openai import OpenAI                       # Official OpenAI client (works with Groq because Groq is OpenAI-compatible)
from transformers import AutoTokenizer          # Hugging Face utility to load model-specific tokenizers

# Load environment variables from the `.env` file into `os.environ`
dotenv.load_dotenv()


class ChatBot:
    """A terminal-based AI chatbot with streaming, token tracking, and memory management."""

    def __init__(self):
        # 1. Initialize the LLM client.
        # Notice we point `base_url` to Groq's servers while using the OpenAI SDK!
        # (Bug fix from original repo: fixed typo `GROQ_APIT_KEY` -> `GROQ_API_KEY`)
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )

        # 2. Initialize conversation history.
        # LLMs are stateless—they don't remember past messages unless we send them again.
        # The 'system' message sets the AI's persona, rules, and behavior.
        self.messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Your name is neon_bot. "
                    "In your first response, introduce yourself. Give short and concise answers."
                ),
            }
        ]

        # 3. Track token usage across the entire session to monitor cost and enforce budgets
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        # Counter to track how many user turns have happened
        self.iteration = 0

    def trim_messages(self, max_number=4):
        """
        Memory Strategy A (Sliding Window):
        Keeps the system prompt plus only the most recent `max_number` messages.
        Useful when you want a hard cap on context size without making extra LLM calls.
        """
        # If the conversation is still short, do nothing
        if len(self.messages) <= max_number:
            return

        # Separate system instructions (which we NEVER want to delete) from chat turns
        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        # Slice the list to keep only the last `max_number` messages
        trimmed_messages = other_messages[-max_number:]

        # Recombine system instructions + recent messages
        self.messages = [*system_messages, *trimmed_messages]

    def summarize_messages(self):
        """
        Memory Strategy B (Rolling Summarization):
        Every 5 turns, compresses the oldest 5 non-system messages into a concise summary.
        This preserves long-term facts while keeping token usage low!
        """
        # Only run every 5th turn
        if self.iteration % 5 != 0:
            return

        # Separate system messages from user/assistant messages
        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        # Ensure we actually have at least 5 messages to summarize
        if len(other_messages) < 5:
            return

        # Split into the oldest 5 messages (to summarize) and newer messages (to keep verbatim)
        early_messages = other_messages[0:5]
        last_messages = other_messages[5:]

        # Ask the LLM to summarize the oldest 5 messages
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            temperature=0.5,  # Moderate temperature for factual, consistent summarization
            messages=[
                {
                    "role": "system",
                    "content": "Summarize these messages concisely, keeping key facts and information.",
                },
                *early_messages,
            ],
        )

        # Wrap the generated summary as a new system message
        summarized_message = {
            "role": "system",
            "content": f"Summary of earlier conversation: {response.choices[0].message.content}",
        }

        # Replace the 5 old messages with the 1 compact summary message
        self.messages = [*system_messages, summarized_message, *last_messages]
        print("
[Memory Manager] Earlier messages were summarized to save tokens.")

    def bot(self, message):
        """Sends the user's message + conversation history to the LLM and streams the reply."""
        # Append the new user message to our conversation history
        self.messages.append({"role": "user", "content": message})

        # Request a streaming completion from the LLM
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
            temperature=0.7,  # Slightly higher temperature (0.7) for natural, conversational replies
            stream=True,      # Receive tokens one chunk at a time as they are generated
        )

        response_text = ""

        # Iterate over each incoming chunk from the server
        for chunk in response:
            # Check if this chunk contains generated text
            if chunk.choices:
                delta = chunk.choices[0].delta.content

                if delta:
                    # Print each token immediately without a newline (`end=""`) and flush buffer
                    print(delta, end="", flush=True)
                    response_text += delta
                    time.sleep(0.02)  # Small pause so you can visually observe streaming

            # The final chunk in a stream often includes token usage statistics
            if getattr(chunk, "usage", None):
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()  # Print a clean newline after the full response finishes

        # Save the assistant's complete reply into history so it remembers it on the next turn
        self.messages.append({"role": "assistant", "content": response_text})

        # Trigger periodic memory summarization if needed
        self.summarize_messages()
        return response_text

    def _load_tokenizer(self):
        """Loads the Llama tokenizer if HF_TOKEN is configured; otherwise falls back to tiktoken."""
        try:
            return AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
        except Exception:
            print("[Info] HF_TOKEN not set or Llama repo gated. Using `tiktoken` fallback tokenizer.")
            return tiktoken.get_encoding("cl100k_base")

    def chat(self):
        """Runs the interactive terminal chat loop with input-length and budget guardrails."""
        encoding = self._load_tokenizer()

        while True:
            self.iteration += 1

            # Read input from the user
            user_input = input('
Ask something (type "q" to terminate): ').strip()

            # Exit condition
            if user_input.lower() == "q":
                print("Good Luck!")
                break

            if not user_input:
                continue

            # Guardrail 1: Count tokens in the user's prompt before sending it to the API
            # (Raised from 10 to 50 tokens so beginners can type normal full sentences!)
            token_count = len(encoding.encode(user_input))
            if token_count > 50:
                print(f"Your prompt ({token_count} tokens) exceeded the 50-token limit. Try a shorter one.")
                continue

            # Guardrail 2: Stop the session if total token usage exceeds our daily budget
            if self.total_tokens > 10_000:
                print("Unfortunately you exceeded the 10,000 total token budget for today.")
                break

            # Send the validated prompt to the bot
            self.bot(user_input)

    def report(self):
        """Prints the final message state, total tokens consumed, and estimated dollar cost."""
        print("
" + "=" * 50)
        print("SESSION REPORT")
        print("=" * 50)
        for message in self.messages:
            print(f"[{message['role'].upper()}]: {message['content']}")

        # Calculate approximate API cost (example rate: $0.05 / 1M input tokens, $0.08 / 1M output tokens)
        estimated_cost = (self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000
        print("-" * 50)
        print(f"Consumed tokens : {self.total_tokens}")
        print(f"Estimated cost  : ${estimated_cost:.6f}")


def main():
    # Entry point: instantiate the ChatBot, start chatting, and print the usage report on exit
    bot = ChatBot()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
