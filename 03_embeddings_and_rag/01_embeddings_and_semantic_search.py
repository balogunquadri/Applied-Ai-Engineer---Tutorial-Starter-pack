"""
================================================================================
MODULE 03 | LESSON 01: Text Embeddings & Semantic Search
================================================================================
What you will learn in this file:
1. What an "embedding" is: converting text into a list of numbers (a vector)
   that captures its meaning rather than just exact keyword matches.
2. How Cosine Similarity measures how close two meanings are (from -1 to +1).
3. How to build a simple semantic search engine both manually (with a loop)
   and using `sentence_transformers.util.semantic_search`.

Prerequisites:
- No API keys required! Runs locally using `all-MiniLM-L6-v2` (~90 MB download).
================================================================================
"""

import dotenv
from sentence_transformers import SentenceTransformer, util  # Library for dense text embeddings & similarity math

dotenv.load_dotenv()

# Load a fast, lightweight embedding model that turns any sentence into a 384-dimensional vector
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def find_closest_manual(query: str, sentences: list[str]) -> tuple[str, float]:
    """
    Manual implementation of semantic search so you can see the math clearly:
    1. Encode all corpus sentences into vectors.
    2. Encode the search query into a vector.
    3. Compute cosine similarity between the query and each sentence, returning the best match.
    """
    # Convert the list of sentences into a 2D tensor of shape (num_sentences, 384)
    embeddings = model.encode(sentences)

    # Convert the single query string into a 1D vector of shape (384,)
    query_embedding = model.encode(query)

    closest_index = 0
    closest_score = -1.0  # Cosine similarity ranges from -1.0 (opposite) to +1.0 (identical)

    # Loop through every sentence vector and measure its angle/similarity to the query vector
    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embedding).item()

        if similarity > closest_score:
            closest_score = similarity
            closest_index = index

    return sentences[closest_index], closest_score


def main():
    # Our tiny knowledge base of sentences
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day",
    ]

    # Notice "I love cats" shares ZERO words with "That is a happy dog",
    # yet semantic search knows both are about pets/animals!
    query = "I love cats"

    # Approach 1: Run our step-by-step manual loop
    best_sentence, best_score = find_closest_manual(query, sentences)
    print(f"Query: '{query}'")
    print(f"Manual Top Match: '{best_sentence}' (score: {best_score:.4f})
")

    # Approach 2: Use SentenceTransformers' optimized `semantic_search` helper for top-K results
    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)
    results = util.semantic_search(query_embedding, embeddings, top_k=2)

    print("Top 2 results via `util.semantic_search`:")
    for hit in results[0]:
        idx = hit["corpus_id"]
        print(f"  - [{hit['score']:.4f}] {sentences[idx]}")


if __name__ == "__main__":
    main()
