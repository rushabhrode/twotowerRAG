# backend/rag_backend/schemas.py
from typing import List, Optional, Literal
from pydantic import BaseModel


ModelId = Literal["v1_1", "v2_1", "custom_rnn"]


class RagRequest(BaseModel):
    query: str
    models: List[ModelId] = ["v1_1", "v2_1", "custom_rnn"]
    topK: int = 3
    useReranker: bool = True  # can be used later


class RetrievedDoc(BaseModel):
    id: str
    text: str
    score: float
    rerankScore: Optional[float] = None
    metadata: Optional[dict] = None


class ModelProcessedResult(BaseModel):
    modelId: ModelId
    rawDocuments: List[RetrievedDoc]
    refinedAnswer: str


class RagMultiModelResponse(BaseModel):
    query: str
    results: List[ModelProcessedResult]
    llmModel: str
    createdAt: str
