"""Build the demo vector index from sample docs (run locally, once).

Embeds the bundled sample documents and saves the FAISS index to
data/index/, so the deployed app can serve retrieval + answers WITHOUT
the embedding model (which is too heavy for free-tier hosting).

Usage:
    python scripts/build_demo_index.py

Commit the resulting data/index/ files so they ship with the deploy.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from app.ingest import loader
from app.ingest.chunker import chunk_units
from app.embed import embedder
from app.retrieve.store import VectorStore


def main() -> None:
    docs = sorted(config.SAMPLE_DIR.glob("*"))
    docs = [d for d in docs if d.suffix.lower() in config.ALLOWED_EXTENSIONS]
    if not docs:
        print(f"No sample docs in {config.SAMPLE_DIR}")
        return

    units = []
    for d in docs:
        units.extend(loader.load_document(d, d.name))
        print(f"  loaded {d.name}")

    chunks = chunk_units(units)
    print(f"  {len(chunks)} chunks")

    print("  embedding (downloads model on first run)...")
    vectors = embedder.embed_texts([c.text for c in chunks])

    store = VectorStore()
    store.add(vectors, chunks)
    out = store.save(config.INDEX_DIR)
    print(f"Saved demo index ({store.size} vectors) to {out}")

    # also precompute the sample-question query vectors, so demo mode needs
    # no embedding model at serve time
    from app.demo import SAMPLE_QUESTIONS, save_demo_query_vectors
    q_vecs = embedder.embed_texts(SAMPLE_QUESTIONS)
    save_demo_query_vectors(
        {q: q_vecs[i].tolist() for i, q in enumerate(SAMPLE_QUESTIONS)})
    print(f"Saved {len(SAMPLE_QUESTIONS)} precomputed question vectors")


if __name__ == "__main__":
    main()
