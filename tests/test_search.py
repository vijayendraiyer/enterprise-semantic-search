"""Basic tests for semantic search validation and retrieval."""

import pytest

from src.search import semantic_search
from src.vector_store import upsert_documents


def test_empty_query_is_rejected():
    with pytest.raises(ValueError, match="query must not be empty"):
        semantic_search("   ")


def test_invalid_result_count_is_rejected():
    with pytest.raises(ValueError, match="n_results must be at least 1"):
        semantic_search("leave policy", n_results=0)


def test_search_returns_expected_hr_document(tmp_path):
    upsert_documents(db_path=str(tmp_path / "chroma"))
    results = semantic_search(
        "How many unused leave days can employees carry forward?",
        department="HR",
        n_results=3,
        db_path=str(tmp_path / "chroma"),
    )

    assert results
    assert any(result["id"] == "HR001" for result in results)
    assert all(result["metadata"]["department"] == "HR" for result in results)
