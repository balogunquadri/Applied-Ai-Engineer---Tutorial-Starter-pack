"""
================================================================================
MODULE 03 | LESSON 02: Retrieval-Augmented Generation (RAG) over a PDF
================================================================================
What you will learn in this file:
1. How to extract text and page numbers from a PDF (`pypdf`).
2. Why we split long documents into small overlapping chunks (`RecursiveCharacterTextSplitter`).
3. How to store and search embeddings in a persistent vector database (`Chroma`).
4. How to make vector ingestion "idempotent" using MD5 hashes so re-running the
   script doesn't create duplicate entries.
5. How to write a strict, citation-enforcing RAG prompt that prevents hallucinations.

Prerequisites:
- Set `GROQ_API_KEY` in your `.env` file.
- `symptoms.pdf` must exist in the same folder as this script.
================================================================================
"""

import hashlib                                                  # Generates deterministic MD5 IDs for chunks
import os                                                       # Handles file paths and environment variables
from pathlib import Path                                        # Clean cross-platform path resolution
import dotenv                                                   # Loads `.env` variables
from openai import OpenAI                                       # Used to call Groq's chat completions API
from pypdf import PdfReader                                     # Reads text page-by-page from PDF files
from langchain_core.documents import Document                   # Standard LangChain container for text + metadata
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Splits text cleanly by token count
from langchain_huggingface import HuggingFaceEmbeddings         # Local embedding model wrapper for LangChain
from langchain_chroma import Chroma                             # Local persistent vector database

# Load GROQ_API_KEY from `.env`
dotenv.load_dotenv()

# Resolve paths relative to THIS script so it runs reliably from any working directory
SCRIPT_DIR = Path(__file__).resolve().parent
PDF_PATH = SCRIPT_DIR / "symptoms.pdf"
CHROMA_DIR = str(SCRIPT_DIR / "chroma")

# 1. Initialize the Groq LLM client
# (Bug fix from original repo: fixed typo `GROQ_APIT_KEY` -> `GROQ_API_KEY`)
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

# 2. Initialize the local embedding model
# `normalize_embeddings=True` ensures all vectors have length 1, making cosine similarity fast and exact
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

# 3. Connect to (or create) a persistent Chroma vector database on disk
vectorstore = Chroma(
    collection_name="medical_data",
    embedding_function=embedding_model,
    persist_directory=CHROMA_DIR,
    collection_metadata={"hnsw:space": "cosine"},  # Use cosine similarity to compare vectors
)


def ask_grounded_llm(query: str, context: str) -> str:
    """
    Sends ONLY the retrieved PDF chunks (`context`) and the user's question to the LLM.
    Strict prompt rules prevent the model from guessing or using outside training data.
    """
    system_prompt = f"""You are a medical information assistant. Answer the user's question using ONLY
the provided source documents below.

Rules you must follow:
1. Base your answer ONLY on the provided sources — do not use outside knowledge.
2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer this question."
3. Cite sources using [Source N] notation whenever you use information from them.
4. If sources contradict each other, mention the contradiction.
5. Be concise — answer in 3-5 sentences unless the question requires more detail.
6. Never speculate or make assumptions beyond what the sources say.

Sources:
{context}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        temperature=0.3,  # Low temperature keeps answers faithful to the retrieved sources
        messages=messages,
    )

    return response.choices[0].message.content


def generate_chunk_ids(docs: list[Document]) -> list[str]:
    """
    Creates a unique MD5 hash from each chunk's text content.
    Why? If you run this script twice, Chroma updates existing IDs instead of inserting duplicates!
    """
    return [hashlib.md5(doc.page_content.encode("utf-8")).hexdigest() for doc in docs]


def read_pdf_file(file_path: Path) -> list[Document]:
    """Reads every page of a PDF and wraps it in a LangChain `Document` with page metadata."""
    reader = PdfReader(str(file_path))

    docs = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        doc = Document(
            page_content=text,
            metadata={"source": file_path.name, "page": index + 1},
        )
        docs.append(doc)

    return docs


def main():
    # Step A: Extract text from `symptoms.pdf`
    print(f"Loading and indexing '{PDF_PATH.name}'...")
    docs = read_pdf_file(PDF_PATH)

    # Step B: Split pages into small chunks (~110 tokens each) with a 10-token overlap
    # Overlap prevents sentences at chunk boundaries from being cut in half without context
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10,
    )
    chunks = splitter.split_documents(docs)

    # Step C: Embed chunks and save them in Chroma with deterministic MD5 IDs
    ids = generate_chunk_ids(chunks)
    vectorstore.add_documents(chunks, ids=ids)
    print(f"Indexed {len(chunks)} chunks into ChromaDB at '{CHROMA_DIR}'.")

    # Step D: Interactive Question-Answering Loop
    while True:
        user_input = input('
Ask a question about symptoms.pdf (type "q" to terminate): ').strip()

        if user_input.lower() == "q":
            print("Good Luck!")
            break

        if not user_input:
            continue

        # Retrieve the top 3 most semantically similar chunks along with their distance/similarity scores
        retrieved_chunks = vectorstore.similarity_search_with_score(user_input, k=3)

        # Format the retrieved chunks with source numbers and page metadata for the LLM
        parts = []
        for i, (doc, score) in enumerate(retrieved_chunks):
            page_num = doc.metadata.get("page", "?")
            parts.append(
                f"Source {i + 1} | page {page_num} | score {score:.3f}
{doc.page_content}"
            )

        context = "

_____

".join(parts)

        # Generate and print the grounded, cited answer
        print("
Answer:")
        print(ask_grounded_llm(user_input, context))


if __name__ == "__main__":
    main()
