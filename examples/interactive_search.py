"""Run interactive semantic searches against the sample enterprise documents."""

from src.search import semantic_search
from src.vector_store import upsert_documents


VALID_DEPARTMENTS = {"HR", "IT", "FINANCE", "OPERATIONS"}


def main() -> None:
    # Ensure the sample documents are available in the local ChromaDB collection.
    count = upsert_documents()
    print(f"Enterprise Semantic Search — loaded {count} sample documents.")
    print("Enter 'exit' or 'quit' to stop.\n")

    while True:
        query = input("Question: ").strip()

        if query.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not query:
            print("Please enter a question.\n")
            continue

        department_input = input(
            "Department (HR, IT, Finance, Operations; Enter for all): "
        ).strip().upper()

        if department_input and department_input not in VALID_DEPARTMENTS:
            print(
                "Unknown department. Choose HR, IT, Finance, Operations, "
                "or leave it blank.\n"
            )
            continue

        try:
            results = semantic_search(
                query=query,
                department=department_input or None,
                n_results=5,
            )
        except ValueError as error:
            print(f"Search input error: {error}\n")
            continue

        print("\nTop matches:")
        if not results:
            print("No matching documents found.")
        else:
            for rank, result in enumerate(results, start=1):
                print(
                    f"\n{rank}. {result['id']} "
                    f"| distance={result['distance']:.4f} "
                    f"| department={result['metadata'].get('department', 'N/A')}"
                )
                print(f"   {result['document']}")

        print("\n" + "-" * 72 + "\n")


if __name__ == "__main__":
    main()
