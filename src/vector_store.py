"""ChromaDB collection creation and document ingestion."""

from pathlib import Path
import chromadb

from data.sample_documents import SAMPLE_DOCUMENTS
from src.embeddings import embed_texts

COLLECTION_NAME = "enterprise_knowledge"
DEFAULT_DB_PATH = "./chroma_db"


def get_collection(db_path: str = DEFAULT_DB_PATH):
    """Return a persistent ChromaDB collection using cosine distance."""
    Path(db_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=db_path)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_documents(
    documents: list[dict] | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Embed and upsert documents; return the number of records submitted."""
    records = documents if documents is not None else SAMPLE_DOCUMENTS
    if not records:
        return 0

    collection = get_collection(db_path)
    texts = [record["text"] for record in records]
    embeddings = embed_texts(texts)

    collection.upsert(
        ids=[record["id"] for record in records],
        documents=texts,
        metadatas=[
            {
                "department": record["department"],
                "doc_type": record["doc_type"],
                "effective_date": record["effective_date"],
                "document_id": record["document_id"],
            }
            for record in records
        ],
        embeddings=embeddings,
    )
    return len(records)
