// src/App.tsx
import { useState } from "react";
import "./App.css";
import { runRagQuery } from "./api/ragClient";
import type {
  RagMultiModelResponse,
  ModelId,
} from "./types/rag";

const ALL_MODELS: ModelId[] = ["v1_1", "v2_1", "custom_rnn"];

function App() {
  const [query, setQuery] = useState("");
  const [selectedModels, setSelectedModels] = useState<ModelId[]>(ALL_MODELS);
  const [topK, setTopK] = useState(3);
  const [useReranker, setUseReranker] = useState(true);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RagMultiModelResponse | null>(null);

  const handleModelToggle = (model: ModelId) => {
    setSelectedModels((prev) =>
      prev.includes(model)
        ? prev.filter((m) => m !== model)
        : [...prev, model]
    );
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const data = await runRagQuery({
        query: query.trim(),
        models: selectedModels,
        topK,
        useReranker,
      });
      setResult(data);
    } catch (err: any) {
      console.error(err);
      setError(err?.message ?? "Something went wrong");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-root">
      <header className="app-header">
        <h1>TTNA Multi-Model RAG Playground</h1>
        <p>Compare v1_1 · v2_1 · custom_rnn (each with its own refined answer)</p>
      </header>

      <main className="app-main">
        <section className="panel panel-form">
          <form onSubmit={handleSubmit} className="query-form">
            <label className="field">
              <span>Query</span>
              <textarea
                rows={4}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a question, e.g. 'What is pulmonary hypertension?'"
              />
            </label>

            <div className="field">
              <span>Models</span>
              <div className="model-checkboxes">
                {ALL_MODELS.map((m) => (
                  <label key={m} className="checkbox-label">
                    <input
                      type="checkbox"
                      checked={selectedModels.includes(m)}
                      onChange={() => handleModelToggle(m)}
                    />
                    {m}
                  </label>
                ))}
              </div>
            </div>

            <div className="field-row">
              <label className="field small">
                <span>Top K</span>
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                />
              </label>

              <label className="field small toggle">
                <span>Use reranker (for BERT models)</span>
                <input
                  type="checkbox"
                  checked={useReranker}
                  onChange={(e) => setUseReranker(e.target.checked)}
                />
              </label>
            </div>

            <button type="submit" disabled={loading || !query.trim()}>
              {loading ? "Running RAG..." : "Run Query"}
            </button>
          </form>

          {error && <div className="error-box">Error: {error}</div>}
        </section>

        <section className="panel panel-results">
          {!result && !loading && (
            <div className="placeholder">
              <p>Run a query to see each model's raw outputs and refined answer.</p>
            </div>
          )}

          {loading && (
            <div className="placeholder">
              <p>Retrieving from ChromaDB & refining with LLM...</p>
            </div>
          )}

          {result && (
            <div className="results">
              <div className="results-meta">
                <span>LLM: {result.llmModel}</span>
                <span>
                  Time: {new Date(result.createdAt).toLocaleString()}
                </span>
              </div>

              <div className="model-grid">
                {result.results.map((modelRes) => (
                  <div key={modelRes.modelId} className="model-card">
                    <h2>Model: {modelRes.modelId}</h2>

                    <section className="section-block">
                      <h3>Raw Retrieved Passages</h3>
                      <div className="docs">
                        {modelRes.rawDocuments.map((doc, idx) => (
                          <div key={doc.id ?? idx} className="doc">
                            <div className="doc-header">
                              <span className="doc-index">#{idx + 1}</span>
                              <span className="doc-scores">
                                score: {doc.score.toFixed(3)}
                                {doc.rerankScore !== undefined &&
                                  ` · rerank: ${doc.rerankScore.toFixed(3)}`}
                              </span>
                            </div>
                            <p className="doc-text">{doc.text}</p>
                            {doc.metadata?.source && (
                              <p className="doc-meta">
                                source: {doc.metadata.source}
                              </p>
                            )}
                          </div>
                        ))}
                      </div>
                    </section>

                    <section className="section-block">
                      <h3>LLM-Refined Answer (for this model only)</h3>
                      <div className="refined-box">
                        {modelRes.refinedAnswer}
                      </div>
                    </section>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
