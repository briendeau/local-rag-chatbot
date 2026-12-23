from unittest.mock import patch, MagicMock
import pytest

from a7_api import ask, Ask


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
