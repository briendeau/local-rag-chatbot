import pytest
from a4_betterrag import make_chunks, cosine  # change a4_betterrag to whatever your module is called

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