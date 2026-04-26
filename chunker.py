"""
Splits long documents into smaller, searchable chunks.

Why chunking?
  - Embedding models work best on short texts (a few sentences)
  - Searching small chunks lets us pinpoint *exactly* which part of a doc is relevant
  - When we send chunks to an LLM, smaller = cheaper and more focused
"""

import re
from pathlib import Path
from typing import List, Dict


def split_into_chunks(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[str]:
    """
    Split text into chunks of approximately `chunk_size` characters,
    with `overlap` characters of overlap between consecutive chunks.

    The overlap prevents losing context at chunk boundaries — if a sentence
    gets cut in half, the next chunk still has the start of it.

    Args:
        text: The raw text to chunk.
        chunk_size: Target size of each chunk in characters.
        overlap: Number of characters to overlap between chunks.

    Returns:
        A list of text chunks.
    """
    # Clean up whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size

        # Try to end the chunk at a sentence boundary
        if end < len(text):
            # Look for the last period, question mark, or exclamation
            # within the last 100 characters of the chunk
            window = text[end - 100:end + 100]
            sentence_end = max(
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
            )
            if sentence_end != -1:
                end = end - 100 + sentence_end + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


def chunk_document(file_path: Path) -> List[Dict]:
    """
    Read a text file and chunk it.

    Returns:
        A list of dicts, each with 'text' and 'source' keys.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = split_into_chunks(text)
    return [
        {
            "text": chunk,
            "source": file_path.name,
            "chunk_id": i,
        }
        for i, chunk in enumerate(chunks)
    ]


def chunk_directory(directory: Path) -> List[Dict]:
    """Chunk all .txt files in a directory."""
    all_chunks = []
    txt_files = list(directory.glob("*.txt"))
    if not txt_files:
        print(f"⚠️  No .txt files found in {directory}")
        return []

    for file_path in txt_files:
        print(f"📄 Chunking {file_path.name}...")
        chunks = chunk_document(file_path)
        print(f"   → {len(chunks)} chunks")
        all_chunks.extend(chunks)

    return all_chunks
