# Applied AI Engineering for Beginners — Hands-On Course

Welcome! This repository is a practical, step-by-step **Applied AI Engineering** course designed for beginners. Every single Python file has been structured into a progressive learning path and annotated **line by line** so you understand not just *what* the code does, but *why* senior AI engineers design systems this way.

---

## Course Curriculum (Follow in Order!)

| Module | File | Core Concepts You Will Master | API Keys Needed |
| :--- | :--- | :--- | :--- |
| **01. LLM Basics & Local Models** | `01_llm_basics_and_local_models/01_streaming_chatbot_and_tokens.py` | OpenAI-compatible SDKs, system prompts, token streaming, token/cost tracking, sliding-window trimming & rolling summarization | `GROQ_API_KEY` *(optional: `HF_TOKEN`)* |
| **01. LLM Basics & Local Models** | `01_llm_basics_and_local_models/02_local_sentiment_classifier.py` | Running local Hugging Face models on your machine without cloud APIs; zero-shot classification | **None** (100% local) |
| **02. Structured Outputs** | `02_structured_outputs_with_pydantic/01_pydantic_data_validation.py` | Defining strict data schemas with Pydantic `BaseModel`, automatic type coercion, and field validation | **None** (pure Python) |
| **02. Structured Outputs** | `02_structured_outputs_with_pydantic/02_llm_structured_extraction.py` | Forcing LLMs to output guaranteed JSON schemas (`with_structured_output`) from unstructured text | `GROQ_API_KEY` |
| **03. Embeddings & RAG** | `03_embeddings_and_rag/01_embeddings_and_semantic_search.py` | Vector embeddings (`all-MiniLM-L6-v2`), cosine similarity math from scratch, and semantic search | **None** (100% local) |
| **03. Embeddings & RAG** | `03_embeddings_and_rag/02_rag_pdf_qa.py` | Full PDF Retrieval-Augmented Generation (RAG) pipeline: PDF extraction, token chunking, ChromaDB vector store, MD5 idempotency, and hallucination-free cited prompts | `GROQ_API_KEY` |
| **04. AI Agents & Memory** | `04_ai_agents_and_memory/01_tool_calling_agent.py` | Building an AI agent that calls custom Python functions and live Tavily web search | `GROQ_API_KEY`, `TAVILY_API_KEY` |
| **04. AI Agents & Memory** | `04_ai_agents_and_memory/02_persistent_memory_agent.py` | Production database memory (`PostgresSaver`), multi-user `thread_id` switching, and automatic summarization middleware | `GROQ_API_KEY`, `DATABASE_URL` |
| **04. AI Agents & Memory** | `04_ai_agents_and_memory/03_multi_agent_supervisor.py` | Multi-agent orchestration: a Supervisor agent delegating tasks to specialized Fruit and Veggie expert agents | `GROQ_API_KEY` |
| **05. LangGraph Workflows** | `05_langgraph_workflows/01_self_correcting_loop.py` | Stateful, cyclic workflows (`StateGraph`), conditional routing, and self-correcting Write → Critique → Revise loops | `GROQ_API_KEY` |

---

## Complete Step-by-Step Setup Guide

### Step 1: Check Your Prerequisites
1. **Python 3.11 or 3.12** installed on your computer. Verify by running:
   ```bash
   python --version
   ```
   *(On macOS/Linux, you may need to use `python3` instead of `python`.)*
2. **A Code Editor** such as [VS Code](https://code.visualstudio.com/) with the official Python extension installed.

---

### Step 2: Create a Virtual Environment & Install Dependencies
Always isolate project dependencies in a virtual environment so packages do not conflict with other Python projects on your computer.

#### Option A: Standard `venv` + `pip` (Recommended for Beginners)
Run these commands in your terminal inside the project root folder:

**On macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

#### Option B: Using `Pipenv`
If you prefer `Pipenv`:
```bash
pip install pipenv
pipenv install
pipenv shell
```

---

### Step 3: Get Your API Keys & Configure `.env`
Create your personal `.env` file by copying the provided template:

```bash
# macOS / Linux
cp .env.example .env

# Windows (Command Prompt / PowerShell)
copy .env.example .env
```

Now open `.env` in your editor and fill in your keys:

1. **`GROQ_API_KEY` (Required for LLM lessons):**
   - Sign up for a free account at [console.groq.com](https://console.groq.com/keys).
   - Click **Create API Key**, copy it, and paste it into `.env`.
2. **`HF_TOKEN` (Optional — Module 01, Lesson 01):**
   - Create a free Read token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
   - Visit [meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) and accept the community license.
   - *Note:* If you skip this, Lesson 01 automatically falls back to `tiktoken` so you won't get blocked!
3. **`TAVILY_API_KEY` (Optional — Module 04, Lesson 01):**
   - Create a free account at [app.tavily.com](https://app.tavily.com/home) (1,000 free searches/month) and paste your key into `.env`.
4. **`DATABASE_URL` (Optional — Module 04, Lesson 02):**
   - Only needed when you reach the PostgreSQL persistent memory lesson.
   - Quickest way to spin up a local Postgres database using Docker:
     ```bash
     docker run --name ai-course-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=ai_course_db -p 5432:5432 -d postgres:16
     ```
   - Then set in `.env`:
     ```env
     DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ai_course_db
     ```

---

### Step 4: Run Your First Lesson!
With your virtual environment activated, run the scripts in order:

```bash
# Start with Module 01, Lesson 01
python 01_llm_basics_and_local_models/01_streaming_chatbot_and_tokens.py
```

For interactive terminal scripts, type your question and press **Enter**, or type **`q`** and press **Enter** to quit cleanly.

---

## Summary of Improvements Made for Beginners

If you are comparing this version to the original repository, here is what was improved for teaching:
1. **Progressive Curriculum Structure:** Reorganized flat files into 5 numbered modules (`01` → `05`) from basic chat completions up to multi-agent systems and cyclic LangGraph workflows.
2. **Line-by-Line Teaching Comments:** Added module headers, prerequisite notes, and plain-English explanations on every import, configuration parameter, and line of logic.
3. **Bug Fixes & Guardrail Tuning:**
   - Fixed the `GROQ_APIT_KEY` environment variable typo in `chat_bot.py` and `rag.py` so they match `GROQ_API_KEY` in `.env`.
   - Added a graceful `tiktoken` fallback in Lesson 01 so students without a gated Hugging Face token can still run the chatbot immediately, and increased the input token limit from `10` to `50` tokens so students can type full sentences.
   - Made `symptoms.pdf` and `chroma/` paths relative to the RAG script (`Path(__file__).resolve().parent`) so the script works regardless of which directory a student runs `python` from.
   - Removed leftover scratch artifacts (`tempCodeRunnerFile.py`) and added `.env.example` + `requirements.txt`.

---

## Troubleshooting Common Beginner Issues

- **`AuthenticationError` / `401 Unauthorized`:** Double-check that your file is named `.env` (not `.env.txt`), sits in the root folder, and has no extra spaces or quotes around `GROQ_API_KEY=...`.
- **`ModuleNotFoundError`:** Your virtual environment is not activated. Run `source .venv/bin/activate` (Mac/Linux) or `.venv\Scripts\Activate.ps1` (Windows) and re-run `pip install -r requirements.txt`.
- **Slow first run on `02_local_sentiment_classifier.py` or `03_embeddings_and_rag`:** Hugging Face downloads model weights (~90 MB – 270 MB) to your local cache (`~/.cache/huggingface`) on the very first run. Subsequent runs start in ~1–2 seconds.
