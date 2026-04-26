"""
NoteWhisper Streamlit web app.

Run with:
    streamlit run src/app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from chatbot import ask  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def main():
    st.set_page_config(page_title="NoteWhisper", page_icon="🤫", layout="wide")

    st.title("🤫 NoteWhisper")
    st.caption("Chat with your documents using AI")

    # Check if index exists
    if not (DATA_DIR / "chunks.json").exists():
        st.warning(
            "⚠️ No documents indexed yet. Run `python src/ingest.py sample_docs/` "
            "to index the sample documents first."
        )
        return

    # Sidebar: settings
    with st.sidebar:
        st.header("⚙️ Settings")
        top_k = st.slider("Number of chunks to retrieve", 1, 10, 3)
        st.markdown("---")
        st.markdown("**📚 Indexed documents:**")
        try:
            import json
            with open(DATA_DIR / "chunks.json") as f:
                chunks = json.load(f)
            sources = sorted({c["source"] for c in chunks})
            for src in sources:
                count = sum(1 for c in chunks if c["source"] == src)
                st.markdown(f"- `{src}` ({count} chunks)")
        except Exception as e:
            st.error(f"Error loading index: {e}")
        st.markdown("---")
        st.caption("💡 Add an API key in `.env` for AI-generated answers")

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 Sources"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(
                            f"**{i}. {src['source']}** "
                            f"(chunk {src['chunk_id']}, score: {src['score']:.2f})"
                        )
                        st.caption(src["text"])

    # Input
    if prompt := st.chat_input("Ask a question about your notes..."):
        # Show user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("Searching your notes..."):
                result = ask(prompt, top_k=top_k)

            st.markdown(result["answer"])
            with st.expander("📚 Sources"):
                for i, src in enumerate(result["sources"], 1):
                    st.markdown(
                        f"**{i}. {src['source']}** "
                        f"(chunk {src['chunk_id']}, score: {src['score']:.2f})"
                    )
                    st.caption(src["text"])

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })


if __name__ == "__main__":
    main()
