"""
================================================================================
MODULE 01 | LESSON 02: Running Local AI Models (Zero-Shot Sentiment Analysis)
================================================================================
What you will learn in this file:
1. Not every AI problem needs a massive cloud LLM or an API key!
2. How to run a lightweight, local Hugging Face model directly on your CPU/GPU.
3. What "Zero-Shot Classification" is: classifying text into custom labels
   without training the model on your specific dataset first.

Prerequisites:
- No API keys required! On the first run, `transformers` will automatically
  download the model weights (~268 MB) and cache them locally.
================================================================================
"""

from transformers import pipeline  # High-level Hugging Face helper for running pre-trained models


class SentimentAnalyzer:
    """Classifies text into positive, negative, or neutral using a local Transformer model."""

    def __init__(self):
        # Load a pre-trained Natural Language Inference (NLI) model locally.
        # "zero-shot-classification" lets us supply ANY candidate labels at runtime.
        print("Loading local sentiment model (this may take a moment on the first run)...")
        self.classifier = pipeline(
            task="zero-shot-classification",
            model="typeform/distilbert-base-uncased-mnli",
        )

    def analyze(self, text: str) -> dict:
        """Scores how likely `text` belongs to each candidate sentiment label."""
        # Define the categories we want the model to choose from
        candidate_labels = ["positive", "negative", "neutral"]

        # Run inference locally and return a dictionary with 'labels' and 'scores'
        result = self.classifier(text, candidate_labels=candidate_labels)
        return result


def main():
    # Create an instance of our local analyzer
    analyzer = SentimentAnalyzer()

    while True:
        # Ask the user for a sentence to classify
        text = input('
Enter some text to analyze (type "q" to terminate): ').strip()

        # Exit condition
        if text.lower() == "q":
            print("Good Luck!")
            break

        if not text:
            continue

        # Run the local model
        sentiment = analyzer.analyze(text)

        # `labels` are sorted from highest confidence score to lowest
        top_label = sentiment["labels"][0]
        top_score = sentiment["scores"][0]
        print(f"Prediction: {top_label.upper()} ({top_score:.1%} confidence)")
        print(f"All scores: {dict(zip(sentiment['labels'], [round(s, 3) for s in sentiment['scores']]))}")


if __name__ == "__main__":
    main()
