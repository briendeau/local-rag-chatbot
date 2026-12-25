# Local RAG from scratch

A small retrieval-augmented generation pipeline that runs **entirely on this machine** via [Ollama](https://ollama.com). No cloud API key required.

This repo is a learning build. The lecture scripts under `aLectures/` cover HTTP chat, embeddings, cosine search, grounded generation, file chunking, tool calls, and a small web API that cites its sources and refuses when the notes don't cover the question.

The Gradio / LangChain / Phi-3.5 app in the repo root is an earlier prototype and works differently.

## What it does

```
notes/*.txt
    → chunk (sliding window)
    → embed with nomic-embed-text
    → cosine-rank against the question, keep the top 3
    → refuse if nothing scores 0.45 or higher        (gate: below_floor)
    → ask llama3.2 whether the notes hold the answer (gate: not_yes)
    → llama3.2 answers only from that context        (gate: yes)
```

The API returns the answer, the passages it used with their file names, and which gate decided. A refusal is always exactly `DON'T KNOW`.

## Stack

| Piece | Choice |
|---|---|
| Runtime | Python 3 + venv |
| Local server | Ollama at `http://localhost:11434/v1` |
| Chat model | `llama3.2` |
| Embedding model | `nomic-embed-text` |
| Client | `openai` Python SDK pointed at localhost |
| Vector store (lectures) | in-memory list + cosine (no Chroma yet) |

## Layout

```
aLectures/
  a1_chat.py          # multi-turn chat against llama3.2
  a2_search.py        # embed notes, rank by cosine
  a3_rag.py           # search + grounded generate (hardcoded notes)
  a4_betterrag.py     # same as A3, notes loaded from files and chunked
  a5_tools.py         # one tool call
  a6_agent.py         # tool loop, capped at 3 calls
  a7_api.py           # web API and page: floor, gate, answer, sources
  a8_eval.txt         # 10 questions checked by hand
  index.html          # the page served at /
  evals/
    questions.jsonl   # 30 questions with expected gate and answer
    run_evals.py      # scores the app on those questions
  tests/              # run without Ollama
  notes/
    json.txt
    ollama.txt
    rag.txt
```

## Setup

```bash
# 1. Ollama app running (or: ollama serve)
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Python env
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
pip install -r aLectures/requirements.txt

# 3. Run from aLectures so the notes/ folder resolves
cd aLectures
python a1_chat.py
python a2_search.py
python a4_betterrag.py

# 4. Web app, then open http://127.0.0.1:8000
uvicorn a7_api:app
```

## Tests

```bash
cd aLectures
python -m pytest
```

The model calls are faked, so the tests don't need Ollama.

## Evals

```bash
cd aLectures
python evals/run_evals.py
```

This needs Ollama. It asks each question 3 times, prints every failure, and scores three things. The gate score is also split into `answered` (answers when it should) and `refused` (refuses when it should).

These results are from the first 10 questions:

| Score | Question it answers | Result |
|---|---|---|
| gate | Did it answer when it should, and refuse when it should? | 100% |
| retrieval | Were the passages holding the answer found? | 100% |
| answer | Did the answer contain the expected facts? | 88% |

Measured with `llama3.2` in December 2026. Numbering the passages in the prompt raised the answer score from 75% to 88%. One question still fails every time: "What methods does a Player have?" The right passages are found, but the notes never say outright that `to_dict` and `from_dict` are its methods, and the model does not work that out.

The set has since grown to 30 questions, 12 of them unanswerable and most of those near misses on the same topics. **The 30-question set has not been scored yet.** To score it and compare score cutoffs:

```bash
python evals/run_evals.py --floors 0.45 0.55 0.65
```

It covers only three short notes, so treat the scores as a baseline. Answers can also change between runs: one question failed all 3 tries in an earlier run and passed in the next three runs.

The OpenAI client uses a dummy key and a local base URL:

```python
OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
```

## Demo checks (A4)

| Question | Expected |
|---|---|
| `what is json?` | Answer drawn from `notes/json.txt` |
| `when was 9/11?` / Super Bowl | `DON'T KNOW` |

## Design notes

- Chat and embeddings are different Ollama endpoints (`/chat/completions` vs `/embeddings`).
- JSON on the wire is text; parsed values still have types (`int`, `bool`, `null`, objects, arrays).
- Live Python objects are not JSON. Persist a `dict` (`to_dict` / `from_dict`), not the object.
- Chunking uses a sliding window (`size=300`, `overlap=50`) so search returns a passage, not a whole file.


## License

Personal learning project.
