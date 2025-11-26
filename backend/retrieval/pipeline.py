# backend/retrieval/pipeline.py
from typing import Dict
from .model_loader import create_retriever
from .base_retriever import BaseRetriever

_retriever_cache: Dict[str, BaseRetriever] = {}


def load_engine(model_id: str) -> BaseRetriever:
    if model_id not in _retriever_cache:
        _retriever_cache[model_id] = create_retriever(model_id)
    return _retriever_cache[model_id]
