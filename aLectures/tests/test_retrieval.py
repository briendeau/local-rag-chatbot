from unittest.mock import MagicMock, patch

import pytest
import a4_betterrag
from a4_betterrag import build_index, cosine, make_chunks, rank

def test_cosine_identical():
    v = [1.0, 0.0, 0.0]
    assert cosine(v, v) == pytest.approx(1.0)

def test_cosine_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert cosine(a, b) == pytest.approx(0.0)

def test_make_chunks_basic():
    # list of (filename, text) tuples — exactly what load_notes returns
    note_strings = [
        ("test.txt", "word " * 100),   # long enough to produce multiple chunks
        ("other.txt", "short"),
    ]
    chunks = make_chunks(note_strings)
    assert len(chunks) >= 2
    assert all(isinstance(c, tuple) and len(c) == 2 for c in chunks)
    # every chunk should still be tied to its original filename
    filenames = {c[0] for c in chunks}
    assert "test.txt" in filenames
    assert "other.txt" in filenames

def test_make_chunks_overlap():
    note_strings = [("a.txt", "abcdefghijklmnopqrstuvwxyz" * 5)]
    chunks = make_chunks(note_strings, size=20, overlap=5)
    assert len(chunks) > 1
    # overlap means consecutive chunks should share some characters
    assert chunks[0][1][-5:] == chunks[1][1][:5]

def test_index_embeds_the_text_not_the_filename():
    with patch("a4_betterrag.embed", return_value=[1.0]) as embed:
        index = build_index([("a.txt", "some fact")])
    embed.assert_called_once_with("some fact")
    assert index == [("a.txt", "some fact", [1.0])]

def test_rank_returns_best_first_and_stops_at_k():
    index = [("far.txt", "far", [0.0, 1.0]), ("near.txt", "near", [1.0, 0.0]), ("mid.txt", "mid", [1.0, 1.0])]
    assert [name for score, name, text in rank([1.0, 0.0], index, k=2)] == ["near.txt", "mid.txt"]

def test_a4_script_runs_and_sends_the_passage_to_the_model(capsys):
    # the script once crashed because it treated (filename, text) pairs as plain text
    client = MagicMock()
    client.chat.completions.create.return_value.choices[0].message.content = "the answer"
    with (
        patch("a4_betterrag.load_notes", return_value=[("a.txt", "some fact")]),
        patch("a4_betterrag.embed", return_value=[1.0]),
        patch("a4_betterrag.client", client),
        patch("builtins.input", return_value="why?"),
    ):
        a4_betterrag.main()
    sent = client.chat.completions.create.call_args.kwargs["messages"][-1]["content"]
    assert sent == "Context:\nsome fact\nQuestion: why?"
    assert "the answer" in capsys.readouterr().out
