// src/types/rag.ts
export type ModelId = "v1_1" | "v2_1" | "custom_rnn";

export interface RagRequest {
  query: string;
  models: ModelId[];
  topK: number;
  useReranker: boolean;
}

export interface RetrievedDoc {
  id: string;
  text: string;
  score: number;
  rerankScore?: number;
  metadata?: Record<string, any>;
}

export interface ModelProcessedResult {
  modelId: ModelId;
  rawDocuments: RetrievedDoc[];
  refinedAnswer: string;
}

export interface RagMultiModelResponse {
  query: string;
  results: ModelProcessedResult[];
  llmModel: string;
  createdAt: string;
}
