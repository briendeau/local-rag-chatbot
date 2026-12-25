"""Score the RAG app on questions.jsonl. Ollama must be running.

    python evals/run_evals.py            # each question 3 times
    python evals/run_evals.py --runs 1
    python evals/run_evals.py --floors 0.45 0.55 0.65   # compare score cutoffs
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

import a7_api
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


def evaluate(client, questions, runs):
    """Ask every question `runs` times. Returns pass/fail lists per score, and the failures."""
    # answered + refused are the gate score split in two, so one can't hide behind the other
    totals = {"gate": [], "answered": [], "refused": [], "retrieval": [], "answer": []}
    failures = []
    for question in questions:
        for run in range(1, runs + 1):
            reply = ask(client, question["question"])
            result = score(question, reply)
            for name, passed in result.items():
                if passed is not None:
                    totals[name].append(passed)
            side = "answered" if question["expected_gate"] == "yes" else "refused"
            totals[side].append(result["gate"])
            failed = [name for name, passed in result.items() if passed is False]
            if failed:
                failures.append((question, run, failed, reply))
    return totals, failures


def percent(results):
    return f"{sum(results) / len(results):.0%}" if results else "n/a"


def compare_floors(client, questions, runs, floors):
    """Print one markdown row per cutoff, ready to paste into the README."""
    names = ["answered", "refused", "retrieval", "answer"]
    print("| cutoff | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    original = a7_api.FLOOR
    try:
        for floor in floors:
            a7_api.FLOOR = floor
            totals, _ = evaluate(client, questions, runs)
            print(f"| {floor} | " + " | ".join(percent(totals[name]) for name in names) + " |", flush=True)
    finally:
        a7_api.FLOOR = original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3, help="times to ask each question")
    parser.add_argument("--floors", type=float, nargs="+", help="score cutoffs to compare")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    questions = load_questions(HERE / "questions.jsonl")
    with TestClient(app) as client:  # builds the index, like starting the server
        if args.floors:
            compare_floors(client, questions, args.runs, args.floors)
            return
        totals, failures = evaluate(client, questions, args.runs)

    for question, run, failed, reply in failures:
        print(f"FAIL {question['id']} run {run} ({', '.join(failed)}): {question['question']}")
        print(f"     gate: {reply['gate']}  answer: {reply['answer']}")
    print()
    for name, results in totals.items():
        print(f"{name:<10}{sum(results)}/{len(results)}  {percent(results)}")


if __name__ == "__main__":
    try:
        main()
    except openai.APIConnectionError:
        sys.exit("Could not reach Ollama. Start it, then try again.")
