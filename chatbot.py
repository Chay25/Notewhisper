"""
The chatbot — combines retrieval with LLM generation.

Three modes:
  1. "anthropic" — uses Anthropic's Claude
  2. "openai"    — uses OpenAI's GPT
  3. "none"      — no LLM, just shows the most relevant chunks (free, offline)
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent))
from retriever import retrieve  # noqa: E402

load_dotenv()


SYSTEM_PROMPT = """You are NoteWhisper, a helpful assistant that answers questions
based ONLY on the provided context from the user's documents.

Rules:
- If the answer is in the context, answer concisely and clearly.
- If the answer is NOT in the context, say "I couldn't find that in your notes."
- Don't make up information.
- When you cite information, mention which document it came from.
"""


def build_prompt(question: str, chunks: list) -> str:
    """Build the user prompt with retrieved context."""
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}: {chunk['source']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    return f"""Here is the context from the user's notes:

{context}

---

Question: {question}

Please answer based only on the context above."""


def answer_with_anthropic(question: str, chunks: list) -> str:
    """Generate an answer using Anthropic Claude."""
    try:
        from anthropic import Anthropic
    except ImportError:
        return "❌ The `anthropic` package isn't installed. Run: pip install anthropic"

    client = Anthropic()
    prompt = build_prompt(question, chunks)

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def answer_with_openai(question: str, chunks: list) -> str:
    """Generate an answer using OpenAI GPT."""
    try:
        from openai import OpenAI
    except ImportError:
        return "❌ The `openai` package isn't installed. Run: pip install openai"

    client = OpenAI()
    prompt = build_prompt(question, chunks)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=500,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


def answer_without_llm(question: str, chunks: list) -> str:
    """No LLM — just return the most relevant chunks formatted nicely."""
    answer = "📚 I found these relevant passages in your notes:\n\n"
    for i, chunk in enumerate(chunks, 1):
        answer += f"--- Excerpt {i} (from {chunk['source']}, relevance: {chunk['score']:.2f}) ---\n"
        answer += f"{chunk['text']}\n\n"
    answer += "💡 Tip: Add an API key in .env for natural-language answers!"
    return answer


def ask(question: str, top_k: int = 3) -> dict:
    """
    Main entry point: ask a question, get an answer.

    Returns:
        A dict with 'answer' and 'sources' keys.
    """
    # Step 1: Retrieve relevant chunks
    chunks = retrieve(question, top_k=top_k)

    # Step 2: Decide which LLM (if any) to use
    provider = os.getenv("LLM_PROVIDER", "none").lower()

    if provider == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
        answer = answer_with_anthropic(question, chunks)
    elif provider == "openai" and os.getenv("OPENAI_API_KEY"):
        answer = answer_with_openai(question, chunks)
    else:
        answer = answer_without_llm(question, chunks)

    return {
        "answer": answer,
        "sources": chunks,
        "provider": provider,
    }


def main():
    """Interactive command-line chat."""
    print("🤫 NoteWhisper — chat with your notes")
    print("   Type your question and press Enter (or 'quit' to exit)\n")

    provider = os.getenv("LLM_PROVIDER", "none").lower()
    if provider == "none" or not (
        os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
    ):
        print("ℹ️  Running without an LLM. Add an API key in .env for fluent answers.\n")

    while True:
        try:
            question = input("❓ > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Bye!")
            break

        if question.lower() in {"quit", "exit", "q"}:
            print("👋 Bye!")
            break
        if not question:
            continue

        result = ask(question)
        print(f"\n🤖 {result['answer']}\n")


if __name__ == "__main__":
    main()
