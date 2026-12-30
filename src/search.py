"""Semantic search over the persistent ChromaDB collection."""

from src.embeddings import embed_query
from src.vector_store import DEFAULT_DB_PATH, get_collection


def semantic_search(
    query: str,
    department: str | None = None,
    n_results: int = 5,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict]:
    """Return ranked document chunks, optionally filtered by department."""
    if not query.strip():
        raise ValueError("query must not be empty")
    if n_results < 1:
        raise ValueError("n_results must be at least 1")

    collection = get_collection(db_path)
    if collection.count() == 0:
        return []

    search_args = {
        "query_embeddings": [embed_query(query)],
        "n_results": min(n_results, collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }
    if department:
        search_args["where"] = {"department": department}

    results = collection.query(**search_args)
    matches = []
    for index, record_id in enumerate(results["ids"][0]):
        matches.append(
            {
                "id": record_id,
                "document": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": results["distances"][0][index],
            }
        )
    return matches
