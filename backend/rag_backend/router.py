# backend/rag_backend/router.py
from datetime import datetime
from typing import List

from fastapi import APIRouter, HTTPException
from .schemas import RagRequest, RagMultiModelResponse, ModelProcessedResult, RetrievedDoc
from .llm import LLMRefiner
from retrieval.pipeline import load_engine
from .db import log_interaction

router = APIRouter(prefix="/rag", tags=["rag"])

_llm_refiner = None


def get_llm_refiner():
    global _llm_refiner
    if _llm_refiner is None:
        _llm_refiner = LLMRefiner()
    return _llm_refiner


@router.post("/query", response_model=RagMultiModelResponse)
async def rag_query(payload: RagRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    llm = get_llm_refiner()
    model_results: List[ModelProcessedResult] = []

    for model_id in payload.models:
        retriever = load_engine(model_id)
        docs_raw = retriever.retrieve(payload.query, top_k=payload.topK)

        if not docs_raw:
            refined = "No relevant documents retrieved for this model."
            raw_docs_pydantic: List[RetrievedDoc] = []
        else:
            raw_docs_pydantic = [
                RetrievedDoc(
                    id=str(d["id"]),
                    text=d["text"],
                    score=float(d.get("score", 0.0)),
                    rerankScore=d.get("rerankScore"),
                    metadata=d.get("metadata"),
                )
                for d in docs_raw
            ]

            passages_text = [d.text for d in raw_docs_pydantic]
            refined = llm.refine_for_model(
                query=payload.query,
                model_id=model_id,
                passages=passages_text,
            )

        model_results.append(
            ModelProcessedResult(
                modelId=model_id,
                rawDocuments=raw_docs_pydantic,
                refinedAnswer=refined,
            )
        )

    response = RagMultiModelResponse(
        query=payload.query,
        results=model_results,
        llmModel=llm.model,
        createdAt=datetime.utcnow().isoformat() + "Z",
    )

    # -----------------------------
    # 🔥 MONGODB LOGGING
    # -----------------------------
    log_interaction({
        "query": payload.query,
        "models": payload.models,
        "topK": payload.topK,
        "useReranker": payload.useReranker,
        "llmModel": llm.model,
        "results": [
            {
                "modelId": r.modelId,
                "rawDocuments": [doc.dict() for doc in r.rawDocuments],
                "refinedAnswer": r.refinedAnswer,
            }
            for r in model_results
        ],
        "createdAt": response.createdAt,
    })
    # -----------------------------

    return response
