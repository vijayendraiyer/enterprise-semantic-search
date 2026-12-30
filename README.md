# Enterprise Semantic Search

A practical, modular example of semantic search over enterprise-style documents using Python, Sentence Transformers and ChromaDB.

This repository accompanies the LinkedIn article series on semantic search, embeddings, vector databases and RAG.

## What this project demonstrates

- Generate 384-dimensional embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Store document chunks, embeddings and metadata in persistent ChromaDB.
- Run semantic similarity search.
- Filter results by metadata such as department.
- Explore why dense retrieval alone is not sufficient for exact identifiers such as incident numbers.

## Architecture

```text
Sample enterprise documents
          |
          v
  Sentence Transformers
  (MiniLM embeddings)
          |
          v
   ChromaDB collection
 (documents + vectors + metadata)
          |
          v
      Search query
          |
          v
   Query embedding + retrieval
          |
          v
  Ranked document chunks
```

See [docs/architecture.md](docs/architecture.md) for more detail.

## Requirements

- Python 3.10+
- pip

## Setup

Clone the repository and move into the project directory:

```bash
git clone https://github.com/vijayendraiyer/enterprise-semantic-search.git
cd enterprise-semantic-search
```

Create and activate a virtual environment.

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The first run downloads the embedding model, so an internet connection is required.

## Run the example

```bash
python -m examples.run_search
```

The script creates or updates a local ChromaDB collection under `./chroma_db`, then runs a few example queries.

To run a query directly from Python:

```python
from src.search import semantic_search

results = semantic_search(
    "How many unused leave days can employees carry forward?",
    department="HR",
    n_results=3,
)

for result in results:
    print(result["id"], result["distance"], result["document"])
```

## Project structure

```text
enterprise-semantic-search/
├── data/
│   └── sample_documents.py
├── docs/
│   └── architecture.md
├── examples/
│   └── run_search.py
├── src/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── search.py
│   └── vector_store.py
├── tests/
│   └── test_search.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Important implementation notes

- The example passes embeddings explicitly to ChromaDB; it does not depend on ChromaDB's default embedding function.
- The collection uses cosine distance. A lower distance indicates a closer match.
- `upsert` inserts new IDs and updates existing IDs. It does not automatically remove source records that have been retired or deleted. A production ingestion pipeline needs explicit delete or tombstone handling.
- The sample dataset is intentionally small and synthetic. It is for learning, not a benchmark of enterprise search quality.
- Dense semantic retrieval can find conceptually similar text, but exact identifiers, ticket numbers and error codes often need lexical or hybrid retrieval.

## Next steps

This is a foundation for experimenting with hybrid retrieval, reranking, chunking strategies, access-control filters and retrieval-augmented generation (RAG).

## License

MIT. See [LICENSE](LICENSE).
