# 🧠 Context-Augmented Code Intelligence Engine

<div align="center">

![Banner](https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=10,14,20&height=200&section=header&text=Code%20Intelligence%20Engine&fontSize=44&fontColor=fff&animation=twinkling&fontAlignY=35&desc=Index%20Any%20Repo%20%E2%80%A2%20Semantic%20Search%20%E2%80%A2%20RAG%20Pipeline%20%E2%80%A2%20Grounded%20Code%20Q%26A&descAlignY=55&descSize=14)

<p>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TypeScript-Ready-3178C6?style=for-the-badge&logo=typescript&logoColor=white"/>
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-00ADD8?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/RAG-Architecture-7c3aed?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Gemini%201.5%20Flash-Free%20API-4285F4?style=for-the-badge&logo=google&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge"/>
</p>

<p>
  <b>Index any GitHub repository or documentation site → Ask developer questions in plain English → Get precise answers grounded in actual source code with zero hallucination.</b><br/>
  A minimal open-source demonstration of context-augmentation for AI coding agents.
</p>

> **The core insight:** Agents are great at generating code. They're terrible at knowing *which repo, package, or doc to look at*. This project makes context — not generation — the first-class citizen.

[Features](#-features) • [Architecture](#-architecture) • [Installation](#-installation) • [How It Works](#-how-it-works) • [Use Cases](#-use-cases) • [FAQ](#-faq)

</div>

---

## 🌟 The Problem This Solves

Modern AI coding agents hallucinate because they lack **up-to-date, grounded context**:

```
❌ Without context augmentation:
   Agent: "Use library_name.connect(host, port)"
   Reality: API changed in v3.0, it's now library_name.client.connect(config)
   Result: Hallucinated code, wasted time, broken builds

✅ With context augmentation:
   Agent retrieves actual source code → answers based on real implementation
   Result: Precise, version-accurate, grounded answers every time
```

This project implements the **retrieval layer** that sits between developer questions and the LLM — the exact problem [Nozomio/Nia](https://trynia.ai) solves at scale for production agent systems.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🐙 **GitHub Repo Ingestion** | Indexes entire repositories — Python, TypeScript, Go, Rust, Java, 15+ languages |
| 🌐 **Docs Site Crawling** | Crawls and indexes full documentation websites automatically |
| 🔍 **Semantic Search** | Finds relevant code by *meaning*, not just keyword matching |
| 💬 **Multi-turn Chat** | Follow-up questions maintain conversation context |
| 📎 **Source Attribution** | Every answer cites exact files and locations — no hallucination |
| ⚡ **FAISS Vector Index** | Sub-millisecond similarity search across thousands of chunks |
| 🗂️ **Smart Chunking** | Overlapping 350-word chunks preserve code context at boundaries |
| 💾 **Persistent Cache** | Indexed repos cached to disk — re-query instantly without re-indexing |
| 🔄 **Multi-source Queries** | Index multiple repos/docs and query across all simultaneously |
| 👁️ **Context Viewer** | Optionally inspect the exact chunks used to generate each answer |

---

## 🖥️ Demo

```
┌─────────────────────────────────────────────────────────────────┐
│  Index: https://github.com/tiangolo/fastapi                     │
│  ✅ Indexed 47 files → 312 searchable chunks                    │
│  ─────────────────────────────────────────────────────────────  │
│                                                                  │
│  YOU                                                             │
│  ╭──────────────────────────────────────────────────────────╮   │
│  │ How does FastAPI handle request validation?              │   │
│  ╰──────────────────────────────────────────────────────────╯   │
│                                                                  │
│  AGENT                                                           │
│  ╭──────────────────────────────────────────────────────────╮   │
│  │ FastAPI uses Pydantic models for automatic request       │   │
│  │ validation. When you declare a parameter with a type     │   │
│  │ annotation, FastAPI calls Pydantic's validator...        │   │
│  │                                                          │   │
│  │ From fastapi/routing.py line 412:                        │   │
│  │ `body_field = get_body_field(dependant=dependant...`     │   │
│  │                                                          │   │
│  │ 📎 fastapi/routing.py  📎 fastapi/params.py             │   │
│  ╰──────────────────────────────────────────────────────────╯   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🧠 Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  INDEXING PIPELINE                                               │
│                                                                  │
│  GitHub URL ──► GitHub Tree API ──► Raw File Fetch              │
│  Docs URL   ──► BFS Web Crawler  ──► HTML → Text                │
│                          │                                       │
│                          ▼                                       │
│              Overlapping Chunker (350w / 60w overlap)           │
│                          │                                       │
│                          ▼                                       │
│         sentence-transformers (all-MiniLM-L6-v2)                │
│         384-dim normalized embeddings per chunk                  │
│                          │                                       │
│                          ▼                                       │
│              FAISS IndexFlatIP (cosine similarity)              │
│              Persisted to disk (.context_cache/)                │
└──────────────────────────┬───────────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────────┐
│  QUERY PIPELINE (every question)                                 │
│                                                                  │
│  User question                                                   │
│      │                                                           │
│      ▼                                                           │
│  Encode with same sentence-transformer model                    │
│      │                                                           │
│      ▼                                                           │
│  FAISS inner-product search → Top-K most relevant chunks        │
│      │                                                           │
│      ▼                                                           │
│  Build grounded prompt:                                          │
│    [System: be precise, cite sources, no hallucination]         │
│    [Context: top-K chunks with source attribution]              │
│    [History: last 2 Q&A turns]                                  │
│    [Question: user's query]                                      │
│      │                                                           │
│      ▼                                                           │
│  Gemini 1.5 Flash (temp=0.15 for factual precision)            │
│      │                                                           │
│      ▼                                                           │
│  Answer + source citations displayed                             │
└──────────────────────────────────────────────────────────────────┘
```

### Design Decisions

| Decision | Choice | Reasoning |
|---|---|---|
| **Embeddings** | all-MiniLM-L6-v2 | Best speed/accuracy for code, runs CPU-only |
| **Vector DB** | FAISS (CPU) | Zero infra, runs locally, production-proven at Meta |
| **LLM** | Gemini 1.5 Flash | 1M context window, free tier, fast |
| **Temperature** | 0.15 | Precision over creativity for code answers |
| **Chunk size** | 350 words | Balances context preservation vs retrieval precision |
| **Overlap** | 60 words | Prevents answers split across chunk boundaries |

---

## 📦 Installation

### Prerequisites
- Python 3.9+ → [Download](https://www.python.org/downloads/)
- Free Gemini API key → [Get here](https://aistudio.google.com) *(no credit card)*

### Step 1 — Clone
```bash
git clone https://github.com/YOUR_USERNAME/context-augmented-dev-agent.git
cd context-augmented-dev-agent
```

### Step 2 — Virtual environment
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### Step 3 — Install
```bash
pip install -r requirements.txt
```

### Step 4 — Run
```bash
streamlit run app.py
```

### Optional — GitHub Token (for private repos or higher rate limits)
```bash
export GITHUB_TOKEN=ghp_your_token_here
```

---

## 💡 Use Cases

| Developer Task | How This Helps |
|---|---|
| 🆕 **Onboarding to new codebase** | "How is authentication implemented?" → precise answer from actual code |
| 📚 **Learning a new library** | "How do I configure middleware in this framework?" → from real docs |
| 🔍 **Code review prep** | "What does the rate limiter do?" → cites exact implementation |
| 🐛 **Debugging** | "Where is X initialized?" → finds every relevant location |
| 🚀 **Upgrading dependencies** | "What changed in the v3 API?" → from actual changelog/docs |
| 📖 **Documentation** | "What parameters does this function accept?" → from source truth |

---

## 📁 Project Structure

```
context-augmented-dev-agent/
│
├── app.py              # 🧠 Full pipeline — ingestion, indexing, retrieval, chat UI
├── requirements.txt    # 📦 7 dependencies
├── .gitignore          # 🚫 Excludes cache, model downloads
├── LICENSE             # 📄 MIT License
└── README.md           # 📖 You are here
│
└── .context_cache/     # ⚡ Auto-created — cached FAISS indexes per source
    └── <md5hash>.pkl
```

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| [sentence-transformers](https://sbert.net) | Local embeddings — all-MiniLM-L6-v2 |
| [FAISS](https://github.com/facebookresearch/faiss) | Vector similarity search (Facebook AI Research) |
| [Gemini 1.5 Flash](https://aistudio.google.com) | Grounded answer generation |
| [BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/) | Docs site crawling |
| [Streamlit](https://streamlit.io) | Web UI |
| [GitHub REST API](https://docs.github.com/en/rest) | Repository tree + file fetching |

---

## 🔭 What This Doesn't Do (Yet)

This is a minimal demonstration. Production systems like [Nia](https://trynia.ai) go further:

- **Continuous monitoring** — re-index when repos update
- **Cross-repo retrieval** — unified index across hundreds of packages
- **Package registry integration** — npm, PyPI, crates.io
- **Research paper indexing** — arxiv, semantic scholar
- **Sub-file granularity** — function-level and class-level chunks
- **Incremental updates** — only re-index changed files
- **Authentication** — private enterprise repos

---

## 🗺️ Roadmap

- [ ] 🔄 Incremental indexing — only re-index changed files
- [ ] 📦 npm / PyPI package indexing from registry
- [ ] 🌿 Branch-aware indexing
- [ ] 🖥️ VS Code extension
- [ ] 🔌 REST API mode — expose as an endpoint for agents
- [ ] 🤖 LangChain / LangGraph tool integration
- [ ] 📊 Retrieval quality metrics dashboard

---

## 🤝 Contributing

1. Fork → `git checkout -b feature/your-idea` → commit → PR

---

## 📄 License

MIT — see [LICENSE](LICENSE).

---

<div align="center">

**⭐ Star this repo if you find it useful!**

*Context is the bottleneck. Let's fix it.*

![Footer](https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=10,14,20&height=100&section=footer)

</div>
