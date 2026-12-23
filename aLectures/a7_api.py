import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
from a4_betterrag import load_notes, make_chunks, embed, cosine
from openai import OpenAI
from fastapi.responses import FileResponse

HERE = Path(__file__).parent

client = OpenAI(
    api_key = "ollama",
    base_url="http://localhost:11434/v1",
)

# the index: (filename, chunk, vector). filled once, when the server starts.
notes_vec = []

@asynccontextmanager
async def lifespan(app):
    # runs at startup, not on import, so tests can import this file without Ollama.
    notes_vec.clear()
    for filename, chunk in make_chunks(load_notes(HERE / "notes")):
        notes_vec.append((filename, chunk, embed(chunk)))
    yield

app = FastAPI(lifespan=lifespan)

class Ask(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse(HERE / "index.html")

FLOOR = 0.45

def said_yes(verdict):
    # models often add punctuation or extra words: "Yes." and "yes, they do" both count.
    return re.match(r"\W*yes\b", verdict, re.IGNORECASE) is not None

def answer_prompt(passages, question):
    # number the passages: run together as one block, llama3.2 mixes them up and answers vaguely.
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(passages, start=1))
    return f"Context:\n{numbered}\n\nQuestion: {question}"

@app.post("/ask")
def ask(body: Ask):
    q_vec = embed(body.question)
    # scoring happens inside ask because we compare q_vec score against the chunk score
    scores = []
    for filename, chunk, vec in notes_vec:
        score = cosine(q_vec, vec)
        scores.append((score, filename, chunk))

    # sort reverse return top 3
    scores.sort(reverse=True)
    top_three = [{"source": filename, "text": chunk} for score, filename, chunk in scores[:3] if score >= FLOOR]
    print(round(scores[0][0], 3) if scores else None)
    print(top_three)

    if not top_three:
        return {"answer": "DON'T KNOW", "chunks": [], "gate": "below_floor"}


    context = "\n".join(item["text"] for item in top_three)
    gate = client.chat.completions.create(
        model="llama3.2",
        temperature=0,
        messages=[
            {"role": "system", "content": "Reply yes or no only."},
            {"role": "user", "content": f"Do these notes contain the answer?\n{context}\nQuestion: {body.question}"},
        ]
    )
    verdict = (gate.choices[0].message.content or "").strip().lower()
    print("GATE:", repr(verdict))
    if not said_yes(verdict):
        return {"answer": "DON'T KNOW", "chunks": top_three, "gate": "not_yes"}
    
    messages = [
            {"role": "system", "content": "Answer in one or two sentences using only words supported by the context. Do not add examples, code, names, or adjectives that are not written in the context."},
            {"role": "user", "content": answer_prompt([item["text"] for item in top_three], body.question)},
        ]

    response = client.chat.completions.create(
        model="llama3.2",
        temperature=0,
        messages=messages,
    )

    
    return {"answer": response.choices[0].message.content,
            "chunks": top_three,
            "gate": "yes",
            }




