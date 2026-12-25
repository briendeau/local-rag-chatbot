from pathlib import Path
import math
from openai import OpenAI

def load_notes(folder):
    texts = []
    for path in Path(folder).glob("*.txt"):
        texts.append((path.name, path.read_text(encoding="utf-8")))
    return texts

def make_chunks(note_strings, size=300, overlap=50):
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap >= size:
        raise ValueError("overlap must be smaller than the chunk size")
    chunks = []
    for file, note in note_strings:
        start = 0
        while start < len(note):
            chunk = note[start:start+size]
            if (chunk):
                chunks.append((file, chunk))
            start = start + (size - overlap)
    return chunks

def embed(text):
    response = client.embeddings.create(
        model="nomic-embed-text",
        input=text,
    )
    return response.data[0].embedding

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)

def build_index(chunks):
    # chunks are (filename, text) pairs. only the text is embedded, the filename is kept for the source.
    return [(filename, text, embed(text)) for filename, text in chunks]

def rank(q_vec, index, k=3):
    # best k chunks as (score, filename, text), highest score first
    scored = [(cosine(q_vec, vec), filename, text) for filename, text, vec in index]
    scored.sort(reverse=True)
    return scored[:k]


client = OpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1"
    )


def main():
    notes = load_notes("notes")
    if not notes:
        raise SystemExit("no .txt files in the notes folder")

    chunks = make_chunks(notes)
    print(len(notes), "files,", len(chunks), "chunks")
    index = build_index(chunks)

    query = input("Ask a question: ")

    # print the top 3 so you can see what the model is about to read
    top_three = rank(embed(query), index)
    for score, filename, text in top_three:
        print(round(score, 3), filename, text)

    context = "\n".join(text for score, filename, text in top_three)
    response = client.chat.completions.create(
        model="llama3.2:latest",
        temperature=0,
        messages=[
            {"role": "system", "content": "use the full relevant context sentence, not a three-word summary, if the question can't be answered there, reply with exactly DON'T KNOW and nothing else."},
            {"role": "user", "content": f"Context:\n{context}\nQuestion: {query}"},
        ],
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
