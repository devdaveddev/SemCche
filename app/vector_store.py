"""
ChromaDB vector store wrapper.

Why ChromaDB?
  • Embeddable — runs in-process, no external server to manage.
  • Persistent — writes to disk so we only index once.
  • Supports metadata filtering — we store newsgroup labels and cluster IDs
    so filtered retrieval is possible downstream.
  • Lightweight — adds minimal dependencies compared to Qdrant/Weaviate.
"""

from typing import Any, Dict, List, Optional

import chromadb
import numpy as np

from app.config import CHROMA_PERSIST_DIR, COLLECTION_NAME


class VectorStore:
    """Manage a ChromaDB collection of newsgroup documents."""

    def __init__(self, persist_dir: str = CHROMA_PERSIST_DIR):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # use cosine distance
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_documents(
        self,
        doc_ids: List[str],
        texts: List[str],
        embeddings: np.ndarray,
        metadatas: List[Dict[str, Any]],
        batch_size: int = 500,
    ) -> None:
        """
        Add documents to the collection in batches.

        Parameters
        ----------
        doc_ids : list[str]
            Unique string IDs for each document.
        texts : list[str]
            Raw document text (stored for retrieval).
        embeddings : np.ndarray
            Pre-computed embeddings, shape (N, dim).
        metadatas : list[dict]
            Per-document metadata (category, original_index, etc.).
        batch_size : int
            Number of documents per ChromaDB upsert call.
        """
        total = len(doc_ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            self.collection.upsert(
                ids=doc_ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end].tolist(),
                metadatas=metadatas[start:end],
            )
        print(f"✅  Upserted {total} documents into ChromaDB")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def query(
        self,
        query_embedding: np.ndarray,
        n_results: int = 5,
        where: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Retrieve the top-k nearest documents by cosine similarity.

        Parameters
        ----------
        query_embedding : np.ndarray
            A single query vector, shape (dim,) or (1, dim).
        n_results : int
            Number of results to return.
        where : dict or None
            Optional metadata filter (e.g. {"cluster_id": 3}).

        Returns
        -------
        dict with keys: ids, documents, metadatas, distances
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        kwargs = {
            "query_embeddings": query_embedding.tolist(),
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            kwargs["where"] = where

        return self.collection.query(**kwargs)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self.collection.count()

    def get_all_embeddings(self) -> np.ndarray:
        """Retrieve all embeddings from the collection as a numpy array."""
        result = self.collection.get(include=["embeddings"])
        return np.array(result["embeddings"], dtype=np.float32)

    def get_all_ids(self) -> List[str]:
        """Return all document IDs."""
        return self.collection.get(include=[])["ids"]

    def update_metadata(
        self,
        doc_ids: List[str],
        metadatas: List[Dict[str, Any]],
        batch_size: int = 500,
    ) -> None:
        """Update metadata for existing documents."""
        for start in range(0, len(doc_ids), batch_size):
            end = min(start + batch_size, len(doc_ids))
            self.collection.update(
                ids=doc_ids[start:end],
                metadatas=metadatas[start:end],
            )
