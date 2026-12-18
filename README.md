# 💬 DJSCE College Chatbot (RAG)

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about **Dwarkadas J. Sanghvi College of Engineering (DJSCE)**: admissions, courses, fees, placements, clubs and more.

It answers **only from the college's own data**, so responses stay grounded and don't make things up.

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| UI | Streamlit |
| LLM | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-large` |
| Vector Database | ChromaDB (Chroma Cloud) |
| Orchestration | LangChain |

---

## 🧠 How It Works

```
 College data (JSON)
        │
        ▼
 Preprocess → Chunk → Embed (text-embedding-3-large)
        │
        ▼
 ChromaDB (vector store)  ◄───────────────┐
                                          │ top-3 similar chunks
 User question ──► Embed query ───────────┘
        │
        ▼
 Context + Question ──► GPT-4o Mini ──► Grounded answer
```

**In simple words:**
1. College information is split into small chunks and converted into **embeddings** (numbers that capture meaning).
2. These are stored in **ChromaDB**.
3. When a user asks something, the question is embedded and the **3 most similar chunks** are retrieved.
4. Those chunks are given to **GPT-4o Mini** along with the question, with the instruction to answer **only from that context**.
5. The answer is formatted and shown in a chat UI.

---

## ✨ Features

- 🔍 **Semantic search** over college data (understands meaning, not just keywords)
- 🎯 **Context-grounded answers** with the prompt forcing the model to say "I don't know" instead of guessing
- ⏱️ **Timeout handling** (10 s) for vector DB queries
- 🛡️ **Error handling** for retrieval failures and LLM failures
- 💬 **Chat history** maintained per session
- 🎨 **Readable output** with emoji-tagged contact details (📧 📞 🌐 🏫) and bullet formatting
- ⚡ **Cached resources** via `st.cache_resource`, so models and DB connect only once

---

## 📚 Data Covered

Institute info · Courses & intake · Fee structure (2026–27) · Curriculum · Departments · Infrastructure · Placements · Student clubs · Research · Admissions · Alumni · Achievements & rankings

---

## 📁 Project Structure

```
├── app.py              # Streamlit chatbot (retrieval + generation)
├── djsce_data.json     # College knowledge base
├── .env                # API keys (not committed)
└── README.md
```

---

## 🚀 Getting Started

### 1. Install dependencies
```bash
pip install streamlit chromadb python-dotenv langchain-chroma langchain-openai
```

### 2. Create a `.env` file
```env
OPENAI_API_KEY=your_openai_key
CHROMA_API_KEY=your_chroma_key
CHROMA_TENANT=your_chroma_tenant
CHROMA_DATABASE=your_chroma_database
```

### 3. Ingest the data
Chunk the JSON, embed it, and store it in the Chroma collection named `djsce_college_info`.

### 4. Run the app
```bash
streamlit run app.py
```

---

## 🔑 Key Design Decisions

- **RAG instead of fine-tuning:** the data changes yearly (fees, placements), so updating the vector DB is cheaper and faster than retraining.
- **Top-3 retrieval:** keeps the prompt small and focused, reducing cost and noise.
- **`text-embedding-3-large`:** higher-quality embeddings for better retrieval accuracy.
- **`gpt-4o-mini`:** low cost and low latency, which is enough for factual Q&A.
- **Strict prompt:** "Use ONLY the context" reduces hallucinations.
- **Chroma Cloud:** managed vector DB with no local infrastructure to maintain.

---

## 🔮 Future Improvements

- Show **source citations** with each answer
- Add **conversation memory** so follow-up questions use earlier context
- Add a **REST API** (FastAPI) so other apps can use the chatbot
- Add **re-ranking** for better retrieval accuracy
- Automate **data refresh** each admission year

---

## 👤 Author

**Faisal Khan**
