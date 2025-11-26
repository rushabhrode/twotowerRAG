# backend/rag_backend/llm.py
from typing import List
from datetime import datetime
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL


class LLMRefiner:
    def __init__(self):
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY not set in environment.")
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model = GROQ_MODEL

    def refine_for_model(
        self,
        query: str,
        model_id: str,
        passages: List[str],
    ) -> str:
        """
        Passages are the raw retrieved texts for ONE model.
        We ask LLM to produce a clean, concise, NON-merged answer
        specific to that model's retrieved context.
        """
        joined = "\n\n".join(
            f"[{i+1}] {p}" for i, p in enumerate(passages)
        )

        prompt = f"""
You are an assistant in a Retrieval-Augmented system with multiple retriever models.
You are currently seeing results ONLY from model: {model_id}.

USER QUERY:
{query}

RETRIEVED PASSAGES (from this single model only):
{joined}

TASK:
- Answer the user's query using ONLY the information in these passages.
- Do NOT mention other models.
- Do NOT say 'according to model X' unless necessary.
- Be concise, clear, and clinically safe where relevant.
- If the context is incomplete, say what is missing instead of hallucinating.
"""

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a careful, concise RAG answer refiner."},
                {"role": "user", "content": prompt.strip()},
            ],
            temperature=0.2,
        )

        return completion.choices[0].message.content.strip()
