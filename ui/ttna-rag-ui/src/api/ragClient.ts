// src/api/ragClient.ts
import axios from "axios";
import type { RagRequest, RagMultiModelResponse } from "../types/rag";

const BACKEND_URL = import.meta.env.VITE_BACKEND_URL as string;

export async function runRagQuery(
  payload: RagRequest
): Promise<RagMultiModelResponse> {
  const res = await axios.post<RagMultiModelResponse>(
    `${BACKEND_URL}/api/rag/query`,
    payload,
    {
      headers: {
        "Content-Type": "application/json",
      },
    }
  );
  return res.data;
}
