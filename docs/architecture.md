# Architecture

**Planned, not implemented:** A React/TypeScript client calls a Python/FastAPI backend over a typed API. Start with a single backend and keep retrieval and model calls behind clear internal boundaries. Keep credentials server-side.

Use LangChain for retrieval and model integration when the first RAG slice needs it. Introduce LangGraph when the product needs explicit multi-step state or branching, not for a linear request. Test with controlled data and model doubles before relying on live providers.

**Pending:** API contract, model and embedding providers, retrieval storage, persistence, and deployment. Choose them against the agreed product scope and data constraints.
