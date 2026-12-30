"""Ingest sample documents and run example semantic searches."""

from src.search import semantic_search
from src.vector_store import upsert_documents


def main() -> None:
    count = upsert_documents()
    print(f"Upserted {count} sample documents.")

    examples = [
        ("How many unused leave days can employees carry forward?", "HR"),
        ("The application is responding slowly because database connections are exhausted.", "IT"),
        ("How are vendor bills checked before payment?", "Finance"),
        ("What should be included when an operational incident is logged?", "Operations"),
        ("INC-10482", "IT"),
    ]

    for query, department in examples:
        print(f"\nQuery: {query} [department={department}]")
        results = semantic_search(query, department=department, n_results=3)
        for rank, result in enumerate(results, start=1):
            print(
                f"{rank}. {result['id']} | "
                f"distance={result['distance']:.4f} | "
                f"{result['document']}"
            )


if __name__ == "__main__":
    main()
