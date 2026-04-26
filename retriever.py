"""
Finds the most relevant chunks for a given question.

We compute cosine similarity between the question's vector and every chunk's
vector, then return the top-K most similar chunks.

When you scale up, you'd swap this for FAISS or a real vector database — but
for thousands of chunks, NumPy is plenty fast and easy to understand.
"""

import json
from pathlib import Path
from typing import List, Dict

import numpy as np

from embedder import embed_query

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def load_index() -> tuple:
    """Load the saved chunks and embeddings from disk."""
    chunks_path = DATA_DIR / "chunks.json"
    embeddings_path = DATA_DIR / "embeddings.npy"

    if not chunks_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError(
            "No index found. Run `python src/ingest.py sample_docs/` first."
        )

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(embeddings_path)
    return chunks, embeddings


def retrieve(query: str, top_k: int = 3) -> List[Dict]:
    """
    Find the top-K most similar chunks to a query.

    Returns each chunk with its similarity score added.
    """
    chunks, embeddings = load_index()

    # Embed the query
    query_vec = embed_query(query)

    # Cosine similarity = dot product (since vectors are pre-normalized)
    similarities = embeddings @ query_vec

    # Get the indices of the top-K most similar chunks
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        chunk = dict(chunks[idx])  # copy
        chunk["score"] = float(similarities[idx])
        results.append(chunk)
    return results


if __name__ == "__main__":
    # Quick test from the command line
    import sys
    if len(sys.argv) < 2:
        print("Usage: python src/retriever.py 'your question here'")
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    print(f"\n🔍 Searching for: {query}\n")
    results = retrieve(query, top_k=3)
    for i, r in enumerate(results, 1):
        print(f"--- Result {i} (score: {r['score']:.3f}) ---")
        print(f"📄 Source: {r['source']} (chunk {r['chunk_id']})")
        print(f"{r['text'][:300]}...")
        print()
