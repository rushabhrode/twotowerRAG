# backend/retrieval/model_loader.py
from typing import Any, Dict
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

from config import MODEL_CONFIG
from .base_retriever import BaseRetriever
from .chroma_engine import ChromaEngine


class BertTwoTowerRetriever(BaseRetriever):
    def __init__(self, model_id: str, model_path: Path):
        super().__init__(model_id)
        # TODO: load your actual two-tower BERT encoder from model_path
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModel.from_pretrained(str(model_path))
        self.model.eval()
        self.chroma = ChromaEngine(model_id)

    def encode_query(self, text: str):
        with torch.no_grad():
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=64,
            )
            outputs = self.model(**encoded)
            # VERY simple: use CLS token. Replace with your pooling logic
            cls_emb = outputs.last_hidden_state[:, 0, :]  # (1, hidden_dim)
            return cls_emb[0].cpu().numpy().astype("float32").tolist()

    def encode_passages(self, texts):
        # You already did this when building Chroma; we don't use this at query time
        raise NotImplementedError

    def retrieve(self, query: str, top_k: int = 3):
        query_emb = self.encode_query(query)
        docs = self.chroma.query_by_embedding(query_emb, top_k=top_k)
        # For now no reranker; we'll integrate later for v1_1/v2_1
        return docs


class CustomRNNRetriever(BaseRetriever):
    def __init__(self, model_id: str, model_path: Path):
        super().__init__(model_id)
        # TODO: load your custom RNN + skip-gram embeddings here
        self.model_path = model_path
        # self.word_to_id, self.id_to_word, self.embedding_matrix, self.rnn_model ...
        self.chroma = ChromaEngine(model_id)

    def encode_query(self, text: str):
        # TODO: use your real RNN encoder
        # For now, just raise
        raise NotImplementedError("Implement custom RNN encoding here.")

    def encode_passages(self, texts):
        raise NotImplementedError

    def retrieve(self, query: str, top_k: int = 3):
        query_emb = self.encode_query(query)  # must return List[float]
        docs = self.chroma.query_by_embedding(query_emb, top_k=top_k)
        return docs


def create_retriever(model_id: str) -> BaseRetriever:
    cfg = MODEL_CONFIG[model_id]
    model_path = Path(cfg["path"])

    if cfg["type"] in ("bert_two_tower", "bert_two_tower_lora"):
        return BertTwoTowerRetriever(model_id, model_path)
    elif cfg["type"] == "custom_rnn":
        return CustomRNNRetriever(model_id, model_path)
    else:
        raise ValueError(f"Unknown model type for {model_id}: {cfg['type']}")
