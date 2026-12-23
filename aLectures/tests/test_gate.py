from unittest.mock import patch, MagicMock
import pytest

from a7_api import ask, Ask, said_yes

@pytest.fixture(autouse=True)
def one_note():
    # a stand-in index, so these tests never need Ollama
    with patch("a7_api.notes_vec", [("note.txt", "a fact", [0.1]*768)]):
        yield

@pytest.mark.parametrize("verdict", ["yes", "Yes", "Yes.", "yes, they do", "**Yes**"])
def test_said_yes(verdict):
    assert said_yes(verdict)

@pytest.mark.parametrize("verdict", ["no", "No.", "", "not yes", "yesterday"])
def test_did_not_say_yes(verdict):
    assert not said_yes(verdict)


def test_below_floor_refuses():
    with (
    patch("a7_api.embed", return_value=[0.1]*768), 
    patch("a7_api.cosine", return_value=0.2),
    ):
        body = Ask(question="anything")
        result = ask(body)
        assert result["answer"] == "DON'T KNOW"
        assert result["gate"] == "below_floor"

def test_gate_says_no():
    # score is high enough but the LLM gate refuses with no
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "no"
    with (
        patch("a7_api.embed", return_value=[0.1]*768),
        patch("a7_api.cosine", return_value=0.8),
        patch("a7_api.client.chat.completions.create", return_value = mock_response)
        ):
            body = Ask(question="anything")
            result = ask(body)
            assert result["answer"] == "DON'T KNOW"
            assert result["gate"] == "not_yes"

def test_gate_says_yes_returns_answer_and_source():
    gate, answer = MagicMock(), MagicMock()
    gate.choices[0].message.content = "Yes."
    answer.choices[0].message.content = "a fact"
    with (
        patch("a7_api.embed", return_value=[0.1]*768),
        patch("a7_api.cosine", return_value=0.8),
        patch("a7_api.client.chat.completions.create", side_effect=[gate, answer]),
    ):
        result = ask(Ask(question="anything"))
    assert result == {
        "answer": "a fact",
        "chunks": [{"source": "note.txt", "text": "a fact"}],
        "gate": "yes",
    }
