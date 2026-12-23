"""Score the RAG app on questions.jsonl. Ollama must be running.

    python evals/run_evals.py            # each question 3 times
    python evals/run_evals.py --runs 1
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))  # so a7_api can be imported from here

import openai
from fastapi.testclient import TestClient

from a7_api import app


def load_questions(path):
    # one JSON object per line
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def has_all(phrases, text):
    text = " ".join(text.lower().split())
    return all(phrase.lower() in text for phrase in phrases)


def score(question, reply):
    """Check one reply. retrieval and answer are None when the app should refuse."""
    should_answer = question["expected_gate"] == "yes"
    answered = reply["gate"] == "yes"  # below_floor and not_yes are both refusals
    result = {"gate": answered == should_answer, "retrieval": None, "answer": None}
    if should_answer:
        found = " ".join(chunk["text"] for chunk in reply["chunks"])
        result["retrieval"] = has_all(question["supporting_passages"], found)
        result["answer"] = answered and has_all(question["expected_answer_contains"], reply["answer"])
    return result


def ask(client, question):
    with contextlib.redirect_stdout(io.StringIO()):  # hide the app's debug prints
        response = client.post("/ask", json={"question": question})
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3, help="times to ask each question")
    runs = parser.parse_args().runs
    if runs < 1:
        parser.error("--runs must be at least 1")

    totals = {"gate": [], "retrieval": [], "answer": []}
    failures = []
    with TestClient(app) as client:  # builds the index, like starting the server
        for question in load_questions(HERE / "questions.jsonl"):
            for run in range(1, runs + 1):
                reply = ask(client, question["question"])
                result = score(question, reply)
                for name, passed in result.items():
                    if passed is not None:
                        totals[name].append(passed)
                failed = [name for name, passed in result.items() if passed is False]
                if failed:
                    failures.append((question, run, failed, reply))

    for question, run, failed, reply in failures:
        print(f"FAIL {question['id']} run {run} ({', '.join(failed)}): {question['question']}")
        print(f"     gate: {reply['gate']}  answer: {reply['answer']}")
    print()
    for name, results in totals.items():
        print(f"{name:<10}{sum(results)}/{len(results)}  {sum(results) / len(results):.0%}")


if __name__ == "__main__":
    try:
        main()
    except openai.APIConnectionError:
        sys.exit("Could not reach Ollama. Start it, then try again.")
