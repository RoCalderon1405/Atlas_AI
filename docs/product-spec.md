# Atlas AI — Product Specification

**Version:** 0.2  
**Status:** Approved  
**Product:** Intelligent Technical Knowledge Platform

## 1. Product overview

Atlas AI is a Retrieval-Augmented Generation (RAG) application that helps software developers find reliable answers in API references, framework guides, and software architecture documents. Its primary goal is to provide useful answers supported by verifiable sources.

## 2. Target users

- Developers working with documented APIs.
- Engineers learning a codebase or framework.
- Small engineering teams maintaining technical knowledge.

V1 serves one local user; multi-user access is not required.

## 3. Core use cases

- **UC-01 — Upload documentation:** Upload a PDF, Markdown, or TXT document. Atlas AI extracts text, chunks it, generates embeddings, and indexes the content.
- **UC-02 — Ask technical questions:** Retrieve relevant chunks and use them to answer questions about APIs, frameworks, or architecture decisions.
- **UC-03 — Verify sources:** Show filenames, relevant excerpts, and PDF page numbers where available.
- **UC-04 — Ask follow-up questions:** Use relevant conversation history within the same session.
- **UC-05 — Handle insufficient evidence:** Explain that the answer cannot be confirmed from indexed documents whenever the retrieved evidence is insufficient, even if retrieval returns results.

## 4. MVP functional scope

### Document ingestion

- Support text-based PDF, Markdown, and TXT. Validate uploads and reject invalid files. The proposed maximum file size is **5 MB (provisional)**.
- Extract text while preserving source metadata. Create chunks and embeddings, store and retrieve vectors through Chroma, and display processing status.

### AI search

- Use an Ollama embedding model for semantic search and retrieve up to four relevant chunks initially.
- Generate answers with a configurable chat model. Cite actual retrieved evidence, use relevant session history, and abstain when evidence is absent or insufficient.

### User interface

- Provide document upload and listing, chat with session history, and source references with excerpts.
- Show clear loading, success, and error states.

### Reliability

- Handle missing models, invalid files, and extraction failures. Keep uploaded files in an application-controlled directory.
- Treat instructions in uploaded documents as data, never as commands. Do not fabricate source references.
- Include focused automated tests and a reproducible RAG evaluation.

## 5. Technical constraints

- Backend: Python and FastAPI, with a single application backend and no microservices.
- Frontend: React and TypeScript.
- AI integration: LangChain and Ollama. Vector storage: persistent Chroma.
- Initial deployment: local development, with no paid cloud services required.
- Conversation history is session-scoped, without durable user accounts.
- Verify supported dependency versions during implementation.

## 6. Out of scope

- Authentication and team permissions.
- OCR for scanned PDFs.
- Website crawling, external web search, and automatic document synchronization.
- Advanced hybrid search and reranking.
- Document version management and approval workflows.
- Autonomous agents and LangGraph orchestration.
- Conversation persistence across application restarts.
- Production cloud deployment and advanced analytics or monitoring dashboards.

## 7. Evaluation

Use a reproducible dataset of **20 questions**: 10 direct document questions, 5 multi-document questions, and 5 questions with insufficient supporting evidence.

- For each of the **15 answerable questions**, label the expected supporting evidence with document IDs and source passages; map those passages to indexed chunks for the evaluated corpus. For multi-document questions, identify every required supporting document.
- Compute **Recall@4** per answerable question: divide the number of distinct expected evidence items matched in the top four retrieved chunks by the total number of expected evidence items for that question. Report the mean across the 15 answerable questions. Separately check each multi-document question for whether **every** required document appears in the top four, and report how many of the five pass.
- Score the **five insufficient-evidence questions separately**: correct abstention rate is the number of correct abstentions divided by five. Include cases where retrieval returns chunks that do not sufficiently support an answer. A correct abstention states that the indexed evidence is insufficient and avoids unsupported technical claims.
- Also report answer correctness, groundedness, source-reference accuracy, and response latency. Record baseline results before setting quantitative targets.

## 8. Acceptance criteria

- **AC-01 — Document indexing:** Each supported file format can be uploaded, indexed, and retrieved with the expected document ID and source metadata.
- **AC-02 — Invalid document handling:** Unsupported, oversized, malformed, or text-empty documents produce clear errors without being marked as successfully indexed.
- **AC-03 — Semantic retrieval:** The retriever returns relevant chunks with source metadata. The evaluation reports Recall@4 and verifies all-required-document retrieval for multi-document questions.
- **AC-04 — Grounded answers:** References correspond to actual retrieved documents and chunks. No document IDs or page references are invented.
- **AC-05 — Insufficient evidence:** The application abstains when supporting evidence is absent or insufficient, even when retrieval returns chunks. The evaluation reports the separate correct abstention rate.
- **AC-06 — Conversation history:** Follow-up questions can use prior messages from the same session. Clearing the session removes that context.
- **AC-07 — Recoverable failures:** Invalid uploads, unavailable Ollama models, and retrieval failures produce controlled errors without terminating the application.
- **AC-08 — Evaluation reproducibility:** A documented command runs the dataset and reports metrics, model configuration, and observed limitations. Focused automated tests pass.
- **AC-09 — Local execution:** A developer can follow the README to start the backend, frontend, and local models without paid services.

## 9. Future development

- **V2:** Reranking, hybrid search, document versioning, and justified LangGraph workflows.
- **V3:** Advanced evaluation, observability, security hardening, deployment, and performance improvements.

## 10. Engineering principles

Build the simplest correct implementation. Favor minimal dependencies, small changes, meaningful tests, and reuse where justified. Optimize token usage and model cost without sacrificing reliability, maintainability, security, or technical accuracy.
