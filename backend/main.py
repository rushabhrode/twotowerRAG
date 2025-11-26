# backend/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from rag_backend.router import router as rag_router

app = FastAPI(
    title="TTNA RAG Backend",
    version="1.0.0",
)

# Allow UI to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(rag_router, prefix="/api")

# Uvicorn entry point:
# uvicorn backend.main:app --reload
