# backend/retrieval/base_retriever.py
from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseRetriever(ABC):
    def __init__(self, model_id: str):
        self.model_id = model_id

    @abstractmethod
    def encode_query(self, text: str):
        ...

    @abstractmethod
    def encode_passages(self, texts: List[str]):
        ...

    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """
        Should return list of dicts with keys:
        - id
        - text
        - score
        - rerankScore (optional, if reranker applied)
        """
        ...
