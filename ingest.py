"""
Index documents so they can be searched.

Usage:
    python src/ingest.py path/to/folder        # all .txt files in folder
    python src/ingest.py path/to/file.txt      # single file

What this does:
  1. Reads each .txt file
  2. Splits it into chunks
  3. Computes embeddings for each chunk
  4. Saves chunks (JSON) and embeddings (NumPy array) to data/
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from chunker import chunk_directory, chunk_document  # noqa: E402
from embedder import embed_texts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/ingest.py <folder-or-file>")
        print("Example: python src/ingest.py sample_docs/")
        sys.exit(1)

    target = Path(sys.argv[1])
    if not target.exists():
        print(f"❌ Path not found: {target}")
        sys.exit(1)

    # Step 1: Chunk
    if target.is_dir():
        chunks = chunk_directory(target)
    else:
        chunks = chunk_document(target)

    if not chunks:
        print("❌ No chunks were created. Check your input files.")
        sys.exit(1)

    print(f"\n✅ Total chunks created: {len(chunks)}")

    # Step 2: Embed
    print(f"\n🧮 Computing embeddings for {len(chunks)} chunks...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    print(f"   Embedding shape: {embeddings.shape}")

    # Step 3: Save
    chunks_path = DATA_DIR / "chunks.json"
    embeddings_path = DATA_DIR / "embeddings.npy"

    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    np.save(embeddings_path, embeddings)

    print(f"\n💾 Saved chunks to: {chunks_path}")
    print(f"💾 Saved embeddings to: {embeddings_path}")
    print("\n✅ Done! Now ask questions:")
    print("   python src/chatbot.py")
    print("   streamlit run src/app.py")


if __name__ == "__main__":
    main()
