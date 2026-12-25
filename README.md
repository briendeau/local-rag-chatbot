# Local RAG, from scratch

Ask questions about your own notes and get answers that cite their sources, or `DON'T KNOW` when the notes don't cover it. Runs entirely on your machine with [Ollama](https://ollama.com). No LangChain, no vector database, no API key.

```
question -> embed -> cosine-rank the note chunks, keep the top 3
         -> refuse if no chunk scores 0.45 or higher
         -> refuse if the model says the notes don't hold the answer
         -> answer from those chunks, and return them as sources
```

- **Measured, not assumed.** 30 test questions, 12 of them unanswerable, score refusals, retrieval and answers separately.
- **Tested without a model.** The unit tests fake the model calls, so they run on every push.

## Quick start

Install Ollama and start it, then:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text

cd aLectures
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn a7_api:app
```

On Mac or Linux, activate with `source .venv/bin/activate`. Then open http://127.0.0.1:8000.

To check it, `pytest` runs without Ollama and the evals need it running:

```bash
python -m pytest
python evals/run_evals.py
```

Design notes, results and the step-by-step scripts are in [aLectures/README.md](aLectures/README.md).

## Limits

- The notes are three short text files, so scores are a baseline, not proof it works on real documents.
- The index lives in memory and is rebuilt at every start.
- It runs locally for one user. There is no login or hosted version yet.

---

## Earlier prototype: PDF chat with Gradio

`app.py` came first: PDF upload and chat using LangChain, Chroma and Phi-3.5-mini. It is separate from the version above and needs an NVIDIA GPU.

![Demo](https://github.com/user-attachments/assets/c6be59f9-d6c1-4c0c-8cff-2e11c973277b)

### How It Works

1. Upload one or more text-based PDFs in the Gradio UI.
2. Pages are split into ~800-character chunks (with 150-character overlap).
3. Chunks are embedded using `all-MiniLM-L6-v2` and stored locally in Chroma.
4. A user question retrieves the top-3 most relevant chunks.
5. Phi-3.5-mini answers using **only** that context.
6. Filename, page number, and snippet sources are displayed directly under the answer.

*This is a working retrieval pipeline, not a wrapped external chatbot API.*

---

### Technical Limitations

* **Hardware Requirement:** Requires an NVIDIA GPU and a **CUDA build** of PyTorch (CPU wheels will crash on `device_map="cuda"`).
* **PDF Types:** Supports text-based PDFs only. Scanned or image-only PDFs will index as empty and fail to retrieve.
* **File Sizing:** Very large files (100MB+) are a poor first test; start with a few small documents.
* **Environment:** Designed for a single local user via Gradio UI (no authentication or Docker containers yet).
* **Dependencies:** Uses `langchain-community` (currently in maintenance, but loaders remain functional).

---

### Quick Start

#### 1. Environment Setup

```bash
python -m venv .venv

# Windows activation:
.venv\Scripts\activate

# Install GPU PyTorch (use cu130 for modern RTX GPUs / newer drivers)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install accelerate langchain langchain-community langchain-huggingface chromadb pypdf sentence-transformers gradio transformers
```

#### 2. Run

```bash
python app.py
```
