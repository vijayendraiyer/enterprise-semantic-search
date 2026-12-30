# Architecture and retrieval notes

## Retrieval flow

1. The sample dataset provides text chunks and metadata.
2. Sentence Transformers loads `all-MiniLM-L6-v2`.
3. Each document chunk is encoded into a normalized 384-dimensional vector.
4. ChromaDB stores the vector alongside the original text and metadata.
5. At query time, the query is embedded with the same model.
6. ChromaDB retrieves the nearest vectors using cosine distance.
7. The application returns document IDs, text, metadata and distances.

## Why normalize embeddings?

The model output is normalized before storage and query. This makes cosine similarity comparisons straightforward and keeps the query and document vector treatment consistent.

## Metadata filtering

The example supports a department filter. ChromaDB applies the filter as part of the query:

```python
where={"department": "HR"}
```

In a real enterprise system, access-control filters must be derived from trusted identity and authorization context on the server. They must not be accepted directly from an untrusted client request.

## Dense retrieval limitation

Dense embeddings are useful for conceptual similarity. They are not a guarantee that exact identifiers such as incident numbers, account codes, error strings or policy IDs will rank first.

For those cases, consider hybrid retrieval:

- Dense retrieval for conceptual and paraphrased matches.
- Lexical retrieval (for example, BM25) for exact terms and identifiers.
- Fusion or reranking to combine candidate sets.

The small synthetic dataset in this repository is an illustration, not a retrieval benchmark. Results can vary by model version, library version and corpus composition.

## Data lifecycle

ChromaDB `upsert` inserts new records and updates records with matching IDs. It does not automatically delete records removed from the source system. Production ingestion needs explicit deletion or tombstone handling, plus a strategy for retries and partial failures.

## Production considerations

Before using this pattern with enterprise data, address:

- Source-system ownership and incremental ingestion.
- Chunking strategy and document-version tracking.
- Metadata quality and effective-date handling.
- Authorization and row/document-level access control.
- Embedding model versioning and re-embedding.
- Stale-record deletion and re-indexing.
- Retrieval evaluation, latency, cost and operational monitoring.
- Data privacy, retention and audit requirements.
