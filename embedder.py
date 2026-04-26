"""
Turns text into vectors (embeddings) so we can search by meaning, not keywords.

Example:
    "I love pizza" and "Pizza is my favorite food" produce similar vectors
    even though they share few words.

We use the `all-MiniLM-L6-v2` model — small (90MB), fast, and runs on CPU.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List


# Lazy-load the model so we don't pay the import cost unless we need it
_model = None


def get_model() -> SentenceTransformer:
    """Load the embedding model (cached after first call)."""
    global _model
    if _model is None:
        print("🧠 Loading embedding model (first time only, ~90MB)...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("   ✓ Model loaded")
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Convert a list of strings into a 2D numpy array of vectors.

    Each row is a 384-dimensional vector representing the meaning of one text.
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        show_progress_bar=len(texts) > 50,
        normalize_embeddings=True,  # makes cosine similarity = dot product
    )
    return np.array(embeddings, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string and return a 1D vector."""
    return embed_texts([query])[0]
