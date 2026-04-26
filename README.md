# 🤫 NoteWhisper

**Chat with your documents using AI.** Upload your notes, articles, or PDFs, and ask questions in plain English. NoteWhisper finds the relevant parts and gives you answers — like ChatGPT, but only about your stuff.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)
![Sentence%20Transformers](https://img.shields.io/badge/sentence--transformers-2.2+-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ What It Does

```
You: What did the article say about climate change effects on agriculture?

NoteWhisper: According to your notes, climate change is expected to reduce
crop yields by 10-25% in tropical regions by 2050. The main factors are
rising temperatures, water scarcity, and increased pest activity.

📚 Found in: climate_notes.txt (chunks 3, 7)
```

NoteWhisper is a **RAG (Retrieval-Augmented Generation)** system — the same pattern used by tools like Perplexity, Notion AI, and ChatGPT's "chat with PDF" feature.

---

## 🧠 What You'll Learn

This project teaches you **the most important pattern in modern AI applications**:

- **Sentence Embeddings** — turning text into numerical vectors that capture meaning
- **Vector Search** — finding similar pieces of text using cosine similarity
- **Document Chunking** — splitting long documents into searchable pieces
- **RAG Architecture** — combining retrieval with generation
- **Prompt Engineering** — asking an LLM the right questions
- **Building AI apps with Streamlit**

---

## 📂 Project Structure

```
notewhisper/
├── data/                      # Your indexed documents (created at runtime)
├── sample_docs/               # Sample text files to try out
│   ├── ai_history.txt
│   ├── healthy_eating.txt
│   └── space_exploration.txt
├── notebooks/
│   └── how_rag_works.ipynb    # Step-by-step tutorial
├── src/
│   ├── chunker.py             # Splits documents into chunks
│   ├── embedder.py            # Creates vector embeddings
│   ├── retriever.py           # Finds relevant chunks for a question
│   ├── chatbot.py             # Generates answers using an LLM
│   ├── ingest.py              # CLI tool to index documents
│   └── app.py                 # Streamlit web app
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/notewhisper.git
cd notewhisper
```

### 2. Set up a virtual environment

```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Add an API key for better answers

NoteWhisper works in two modes:

- **No API key:** Returns the most relevant chunks directly (works offline, no costs)
- **With API key:** Uses an LLM (Anthropic Claude or OpenAI) to write fluent answers

To use the LLM mode, copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
# Then edit .env and add your API key
```

### 5. Index the sample documents

```bash
python src/ingest.py sample_docs/
```

### 6. Start chatting!

**Web app (recommended):**
```bash
streamlit run src/app.py
```

**Or in the terminal:**
```bash
python src/chatbot.py
```

---

## 📊 How It Works

```
1. INGEST              2. RETRIEVE              3. GENERATE
┌─────────────┐        ┌─────────────┐         ┌─────────────┐
│  Your docs  │        │  Question:  │         │  LLM uses   │
│      ↓      │        │  "What is   │         │  retrieved  │
│   Chunks    │        │   X?"       │         │  chunks to  │
│      ↓      │   →    │      ↓      │   →     │  write an   │
│ Embeddings  │        │  Find top 3 │         │  answer     │
│      ↓      │        │  similar    │         │             │
│   Stored    │        │  chunks     │         │             │
└─────────────┘        └─────────────┘         └─────────────┘
```

1. **Ingest:** Each document is split into ~500-character chunks. Each chunk is converted into a vector (embedding) using the `all-MiniLM-L6-v2` model. Vectors and chunks are saved to disk.

2. **Retrieve:** When you ask a question, it's also turned into a vector. We compute cosine similarity to find the top-K most similar chunks.

3. **Generate:** The retrieved chunks plus your question are sent to an LLM, which generates a natural-language answer grounded in your documents.

---

## 🛠️ Tech Stack

| Component | Tool | Why |
|-----------|------|-----|
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) | Free, fast, runs locally |
| Vector storage | NumPy + JSON | No database needed for learning |
| LLM (optional) | Anthropic Claude or OpenAI GPT | Highest-quality answers |
| Web UI | Streamlit | Beautiful UI in Python |
| Document loading | Plain text files | Simple to start |

---

## 🔮 Ideas to Extend

- **Add PDF support** with `pypdf`
- **Replace NumPy with FAISS or ChromaDB** for faster search at scale
- **Add chat history** so you can have multi-turn conversations
- **Support multiple document collections** (work notes, school notes, etc.)
- **Deploy to Hugging Face Spaces or Streamlit Cloud**
- **Add citations** that link back to specific sections of source docs
- **Try different embedding models** and compare retrieval quality

---

## 📜 License

MIT License — use it, learn from it, build on it.

---

## 🙋 Author

Built as a learning project to understand RAG and modern AI applications. ⭐ this repo if you found it useful!
