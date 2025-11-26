# backend/retrieval/chroma_engine.py
from typing import List, Dict, Any
from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import EmbeddingFunction

from config import CHROMA_DB_ROOT, CHROMA_COLLECTIONS


class DummyEmbeddingFunction(EmbeddingFunction):
    """
    We don't embed text here because we already stored embeddings when building
    the Chroma index using your models.
    We just query by raw vector from your retrievers.
    """

    def __call__(self, texts: List[str]) -> List[List[float]]:
        raise RuntimeError("We use pre-computed embeddings; this should not be called.")


class ChromaEngine:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.db_path: Path = CHROMA_DB_ROOT / model_id

        self.client = chromadb.PersistentClient(path=str(self.db_path))
        collection_name = CHROMA_COLLECTIONS[model_id]
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=DummyEmbeddingFunction(),
        )

    def query_by_embedding(
        self,
        embedding: List[float],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances", "ids"],
        )

        docs = []
        for i in range(len(res["ids"][0])):
            docs.append(
                {
                    "id": res["ids"][0][i],
                    "text": res["documents"][0][i],
                    "score": float(res["distances"][0][i]),
                    "metadata": res["metadatas"][0][i],
                }
            )
        return docs
