from unittest.mock import patch

import pytest

import a7_api
from a4_betterrag import load_notes, make_chunks
from run_evals import HERE, compare_floors, evaluate, has_all, load_questions, score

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


def test_supporting_passages_exist_in_a_single_chunk():
    # a typo in a passage, or one cut in half by chunking, would look like a retrieval failure
    chunks = [text for _, text in make_chunks(load_notes(HERE.parent / "notes"))]
    for q in load_questions(HERE / "questions.jsonl"):
        for passage in q["supporting_passages"]:
            assert any(has_all([passage], chunk) for chunk in chunks), (q["id"], passage)


def test_evaluate_splits_answered_and_refused():
    questions = [dict(ANSWERABLE, question="a"), dict(UNANSWERABLE, question="b")]
    # answers both: right for the first, wrong for the second
    r = reply("yes", "Port 11434.", "Ollama listens on port 11434.")
    with patch("run_evals.ask", return_value=r):
        totals, failures = evaluate(None, questions, runs=2)
    assert totals["answered"] == [True, True]
    assert totals["refused"] == [False, False]
    assert len(failures) == 2


def test_compare_floors_uses_each_floor_then_restores_it(capsys):
    seen, before = [], a7_api.FLOOR

    def fake_ask(client, question):
        seen.append(a7_api.FLOOR)
        return reply("below_floor")

    with patch("run_evals.ask", fake_ask):
        compare_floors(None, [dict(UNANSWERABLE, question="b")], 1, [0.5, 0.6])
    assert seen == [0.5, 0.6]
    assert a7_api.FLOOR == before
    assert "| 0.6 | n/a | 100% | n/a | n/a |" in capsys.readouterr().out
