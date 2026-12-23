import pytest

from run_evals import HERE, has_all, load_questions, score

ANSWERABLE = {
    "expected_gate": "yes",
    "expected_answer_contains": ["11434"],
    "supporting_passages": ["listens on port 11434"],
}
UNANSWERABLE = {"expected_gate": "no", "expected_answer_contains": [], "supporting_passages": []}


def reply(gate, answer="DON'T KNOW", text=""):
    return {"gate": gate, "answer": answer, "chunks": [{"source": "n.txt", "text": text}] if text else []}


def test_right_answer_passes_everything():
    r = reply("yes", "Port 11434.", "Ollama listens on port 11434.")
    assert score(ANSWERABLE, r) == {"gate": True, "retrieval": True, "answer": True}


def test_wrong_answer_with_right_passage_blames_the_answer():
    r = reply("yes", "Port 80.", "Ollama listens on port 11434.")
    assert score(ANSWERABLE, r) == {"gate": True, "retrieval": True, "answer": False}


def test_refusing_an_answerable_question_fails():
    assert score(ANSWERABLE, reply("below_floor")) == {"gate": False, "retrieval": False, "answer": False}


@pytest.mark.parametrize("gate", ["below_floor", "not_yes"])
def test_both_refusals_count_as_no(gate):
    assert score(UNANSWERABLE, reply(gate)) == {"gate": True, "retrieval": None, "answer": None}


def test_answering_an_unanswerable_question_fails():
    assert score(UNANSWERABLE, reply("yes", "Paris."))["gate"] is False


def test_has_all_ignores_case_and_line_breaks():
    assert has_all(["local model runner"], "Ollama is a Local\nmodel  runner")
    assert not has_all(["local", "missing"], "local")


def test_every_question_is_complete():
    questions = load_questions(HERE / "questions.jsonl")
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert q["expected_gate"] in ("yes", "no")
        assert bool(q["expected_answer_contains"]) == (q["expected_gate"] == "yes")
