# Doc-Chat 📄💬

[![tests](https://github.com/JubayerRafin/doc-chat/actions/workflows/tests.yml/badge.svg)](https://github.com/JubayerRafin/doc-chat/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![RAG from scratch](https://img.shields.io/badge/RAG-no%20framework-purple)

**Chat with your documents — and get answers that cite their sources.** Upload PDFs, Word docs, or text files, ask questions in plain language, and get answers grounded in your documents with citations to the exact source passage. If the answer isn't in your documents, it says so instead of making something up.

> A retrieval-augmented generation (RAG) pipeline built **from scratch** — no RAG framework — to demonstrate the underlying architecture: chunking, embeddings, vector search, and grounded generation.

<img width="1526" height="986" alt="Screenshot 2026-08-21 015111" src="https://github.com/user-attachments/assets/cd0aa916-7d2c-49df-aba3-2c789f4c83d8" />


**🔗 [Try the live demo](https://doc-chat-2o9ghd3ukpb6sqjjshidx4.streamlit.app)** · *(runs in demo mode over sample documents — see "Deployment" for why)*

## What it does

- **Answers from your documents** — retrieval-augmented generation over PDFs, DOCX, TXT, MD
- **Cites its sources** — every claim points to the passage it came from (`handbook.md`, `contract.pdf (p.3)`)
- **Refuses to hallucinate** — if the documents don't contain the answer, it says so
- **Multi-turn** — follow-up questions ("what about the second clause?") are rewritten into standalone queries before retrieval, so they actually work
- **Privacy-friendly** — embeddings run locally; only the question and retrieved snippets go to the LLM

## How it works

```
Documents (PDF/DOCX/TXT/MD)
  └─> Chunking (boundary-aware: paragraph → sentence → hard cut, with overlap)
       └─> Embedding (local sentence-transformers, 384-dim, normalized)
            └─> Vector index (FAISS, cosine similarity)
                 └─> [Question] ─> condense follow-ups ─> retrieve top-k
                      └─> Grounded generation (Claude, cite-your-sources prompt)
                           └─> Answer with citations + source passages
```

## Design decisions

**Built without a RAG framework (no LangChain).** Every stage — chunking, embedding, vector store, retrieval, generation — is hand-built. This keeps the app lean enough to deploy on free hosting, makes it fully debuggable, and demonstrates the retrieval architecture rather than hiding it behind abstractions. LangChain/LlamaIndex integration is straightforward for larger production systems.

**Local embeddings, API generation.** Document embedding uses a local sentence-transformers model — no embeddings API needed, and document content never leaves the machine for retrieval. Only the final question plus retrieved snippets are sent to the LLM. This is the privacy story built in: sensitive documents can be embedded and searched entirely on-premise.

**FAISS for vector search.** Lightweight, fast, in-memory, with disk persistence. No database server. Swappable for Chroma/Pinecone/Qdrant in larger deployments.

**Grounding over fluency.** The generation prompt forces the model to answer only from the retrieved passages, cite passage numbers, and admit when the answer isn't present. Most RAG demos hallucinate confidently; this one is built to say "I couldn't find that."

**Boundary-aware chunking with overlap.** Splitting on paragraph → sentence → hard-cut boundaries (never mid-word), with character overlap so a fact near a chunk edge appears in both neighbors and can't fall through the crack. Retrieval quality is won or lost here.

## Setup (local, live embedding)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Mac/Linux: source .venv/bin/activate
pip install -r requirements-full.txt
set ANTHROPIC_API_KEY=sk-ant-...          # Windows (PowerShell: $env:ANTHROPIC_API_KEY=...)
streamlit run app.py
```

Python 3.11 or 3.12 (PyTorch and FAISS wheels are most reliable on these).
First run downloads the embedding model (~90 MB, cached after).

## Tests

```bash
pytest          # 34 tests
```

Covers loading (all four formats), chunking (including the overlap and
falsy-zero edge cases), vector store (ranking, citations, persistence),
answer grounding and degradation, and multi-turn condensation — all with
mocked API calls, no key required to run the suite.

## Deployment (demo mode)

The local embedding model (sentence-transformers + PyTorch) exceeds free-tier memory limits. So the deployed app runs in **demo mode**: a prebuilt vector index over two sample documents, with precomputed vectors for a set of sample questions. Retrieval, grounding, citations, and the LLM answer are all live — only the embedding of *new* uploads is unavailable on the demo host.

To build the demo artifacts (run locally once, then commit `data/index/`):
```bash
python scripts/build_demo_index.py
```

For live embedding of arbitrary uploads, run locally with `requirements-full.txt`, or deploy to a host with more memory (the embedding layer is swappable).

## Limitations and next steps

- Retrieval quality is covered by unit tests but not yet measured on a labeled question set. A small benchmark (recall@k and answer faithfulness) is the next step.
- The hosted demo cannot embed new uploads because of free-tier memory; run locally for that.

## Project structure

```
app/
├── ingest/     loader.py (PDF/DOCX/TXT/MD → text), chunker.py (boundary-aware)
├── embed/      embedder.py (local sentence-transformers, lazy-loaded)
├── retrieve/   store.py (FAISS index + chunk metadata + persistence)
├── generate/   answerer.py (grounded generation), conversation.py (multi-turn)
└── demo.py     demo-mode detection + prebuilt-index serving
scripts/        build_demo_index.py
tests/          34 tests
```

## Tech stack

Python · Streamlit · sentence-transformers · FAISS · Anthropic API · PyMuPDF · python-docx
