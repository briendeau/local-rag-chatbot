from fastapi import FastAPI
from pydantic import BaseModel
from a4_betterrag import load_notes, make_chunks, embed, cosine
from openai import OpenAI
from fastapi.responses import FileResponse


app = FastAPI()

client = OpenAI(
    api_key = "ollama",
    base_url="http://localhost:11434/v1",
)

notes = load_notes("notes")
chunks = make_chunks(notes)

# loop through chunks and embed each one and put it next to the chunk.
notes_vec = []
for filename, chunk in chunks:
    notes_vec.append((filename, chunk, embed(chunk)))

class Ask(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse("index.html")

FLOOR = 0.45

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
    if verdict != "yes":
        return {"answer": "DON'T KNOW", "chunks": top_three, "gate": "not_yes"}
    
    messages = [
            {"role": "system", "content": "Answer in one or two sentences using only words supported by the context. Do not add examples, code, names, or adjectives that are not written in the context."},
            {"role": "user", "content": context + "\nQuestion: " + body.question},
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




