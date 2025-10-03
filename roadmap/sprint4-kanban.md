# Sprint 4 Kanban Board

| Status      | Task | Description | Estimate |
|-------------|------|-------------|----------|
| To Do       | Async Remote Embedder | Implement `RemoteEmbedder` subclass with config-driven backend selection, HTTPX async support, and robust timeout/retry handling. | 6h |
| To Do       | Similarity Utilities | Extract cosine and dot product similarity helpers into `textura/utils/similarity.py` with dedicated tests. | 3h |
| To Do       | RetrievalAgent Tests | Add unit tests for the retrieval agent, including Milvus vector store and Google GenAI mocks. | 5h |
| To Do       | Embedder Fallback Tests | Refactor and validate fallback to `RemoteEmbedder` when `sentence_transformers` is unavailable. | 4h |
| To Do       | Structured Logging | Replace `print` statements across agents and CLI with JSON-formatted logging utilities. | 4h |
| To Do       | Architecture Diagram | Update README with an ingestion and agent workflow diagram using Mermaid or similar tooling. | 2h |
| To Do       | Plugin Support Docs | Expand CONTRIBUTING guide with instructions for custom embedders, chunkers, and vector stores. | 2h |
| Stretch     | CLI Index Flag | Enable vector store selection (FAISS or Milvus) via a new `--index` CLI option. | 5h |
| Stretch     | Rich Progress Bars | Add `rich`-powered progress indicators to ingest, extract, and weave CLI commands. | 4h |

*Sprint Goal: Strengthen extensibility and reliability by introducing pluggable embeddings, structured logging, and comprehensive test coverage for the retrieval layer.*
