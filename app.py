"""
app.py — Context-Augmented Code Intelligence Engine
Index any GitHub repo or docs URL → Ask developer questions →
Get precise answers grounded in actual source code and documentation.

This is a minimal open-source demonstration of context-augmentation
for AI coding agents — the core problem Nozomio/Nia solves at scale.

Stack: Python · Streamlit · FAISS · sentence-transformers · Gemini
"""

import streamlit as st
import google.generativeai as genai
import requests
import faiss
import numpy as np
import pickle
import hashlib
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse, urljoin
from sentence_transformers import SentenceTransformer
from bs4 import BeautifulSoup

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Code Intelligence Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .main { background: #07080d; }

  .hero {
    background: linear-gradient(135deg, #07080d 0%, #0d0a1a 50%, #07080d 100%);
    border: 1px solid #1a1a30;
    border-radius: 16px;
    padding: 36px 40px;
    text-align: center;
    margin-bottom: 24px;
  }
  .hero h1 { font-size: 38px; font-weight: 700; color: #fff; margin: 0 0 8px; }
  .hero p  { color: #64748b; font-size: 14px; margin: 0; }

  .context-chunk {
    background: #080a14;
    border: 1px solid #1a1a30;
    border-left: 3px solid #7c3aed;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 6px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #94a3b8;
    white-space: pre-wrap;
    max-height: 200px;
    overflow-y: auto;
  }

  .answer-box {
    background: #080a14;
    border: 1px solid #1a1a30;
    border-left: 4px solid #22d3ee;
    border-radius: 0 12px 12px 0;
    padding: 20px 24px;
    font-size: 15px;
    line-height: 1.85;
    color: #cbd5e1;
    margin: 12px 0;
  }

  .bubble-user {
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    color: #e0e7ff;
    border-radius: 18px 18px 4px 18px;
    padding: 12px 18px;
    margin: 8px 0 8px 80px;
    font-size: 14px;
    line-height: 1.6;
  }
  .bubble-ai {
    background: #0c0e1a;
    border: 1px solid #1e2040;
    color: #cbd5e1;
    border-radius: 18px 18px 18px 4px;
    padding: 14px 18px;
    margin: 8px 80px 8px 0;
    font-size: 14px;
    line-height: 1.75;
  }
  .bubble-label {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 5px;
  }
  .source-pill {
    display: inline-block;
    background: #1e1b4b;
    border: 1px solid #3730a3;
    color: #818cf8;
    padding: 2px 10px;
    border-radius: 10px;
    font-size: 11px;
    margin: 3px 2px 0;
    font-family: 'JetBrains Mono', monospace;
  }

  .stat-card {
    background: #080a14;
    border: 1px solid #1a1a30;
    border-radius: 10px;
    padding: 14px;
    text-align: center;
  }
  .stat-val   { font-size: 22px; font-weight: 700; color: #818cf8; }
  .stat-label { font-size: 10px; color: #475569; text-transform: uppercase; letter-spacing: 1.5px; margin-top: 3px; }

  .indexed-item {
    background: #080a14;
    border: 1px solid #1a1a30;
    border-radius: 6px;
    padding: 8px 14px;
    margin: 4px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #64748b;
    display: flex;
    justify-content: space-between;
  }

  div.stButton > button {
    background: linear-gradient(135deg, #4c1d95, #7c3aed);
    color: white;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-size: 14px;
    width: 100%;
  }
  div.stButton > button:hover { opacity: 0.85; }
  .stTextInput input, .stTextArea textarea {
    background: #080a14 !important;
    border-color: #1a1a30 !important;
    color: #e2e8f0 !important;
    font-family: 'JetBrains Mono', monospace !important;
  }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 350
CHUNK_OVERLAP = 60
TOP_K         = 6
CACHE_DIR     = ".context_cache"
MAX_PAGES     = 25       # max pages to crawl from a docs site
MAX_FILES     = 60       # max files to index from a GitHub repo
os.makedirs(CACHE_DIR, exist_ok=True)

# ── Load embedder ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()

# ── GitHub repo ingestion ──────────────────────────────────────────────────────
def parse_github_url(url: str) -> tuple[str, str]:
    """Extract owner and repo from a GitHub URL."""
    parts = url.rstrip("/").split("/")
    if "github.com" in url and len(parts) >= 5:
        return parts[-2], parts[-1].replace(".git", "")
    raise ValueError("Invalid GitHub URL")

def fetch_github_tree(owner: str, repo: str, branch: str = "main") -> list[dict]:
    """Fetch the full file tree of a GitHub repo via API."""
    headers = {}
    token   = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"token {token}"

    # Try main, then master
    for br in [branch, "master", "develop"]:
        url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{br}?recursive=1"
        r   = requests.get(url, headers=headers, timeout=10)
        if r.status_code == 200:
            return r.json().get("tree", []), br
    return [], branch

def fetch_github_file(owner: str, repo: str, path: str, branch: str) -> str:
    """Fetch raw content of a file from GitHub."""
    url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"
    r   = requests.get(url, timeout=10)
    if r.status_code == 200:
        return r.text
    return ""

CODE_EXTENSIONS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs",
    ".java", ".cpp", ".c", ".h", ".cs", ".rb", ".php",
    ".md", ".txt", ".yaml", ".yml", ".toml", ".json",
    ".html", ".css", ".sh", ".sql",
}

def ingest_github_repo(url: str, progress_bar) -> list[dict]:
    """Ingest a GitHub repository into documents."""
    owner, repo = parse_github_url(url)
    tree, branch = fetch_github_tree(owner, repo)
    if not tree:
        raise ValueError(f"Could not fetch repo tree. Check URL or try adding a GITHUB_TOKEN env var.")

    # Filter to relevant files, skip huge ones
    files = [
        f for f in tree
        if f["type"] == "blob"
        and Path(f["path"]).suffix.lower() in CODE_EXTENSIONS
        and f.get("size", 0) < 100_000  # skip files > 100KB
    ][:MAX_FILES]

    docs = []
    for i, file in enumerate(files):
        progress_bar.progress((i + 1) / len(files), text=f"Indexing {file['path']}...")
        content = fetch_github_file(owner, repo, file["path"], branch)
        if content and len(content.strip()) > 30:
            docs.append({
                "source": file["path"],
                "content": content,
                "type": "code",
                "url": f"https://github.com/{owner}/{repo}/blob/{branch}/{file['path']}",
            })
        time.sleep(0.05)  # be nice to GitHub API

    return docs

# ── Docs site ingestion ────────────────────────────────────────────────────────
def ingest_docs_url(base_url: str, progress_bar) -> list[dict]:
    """Crawl a documentation site and extract text."""
    visited = set()
    to_visit = [base_url]
    docs = []
    domain = urlparse(base_url).netloc

    while to_visit and len(docs) < MAX_PAGES:
        url = to_visit.pop(0)
        if url in visited:
            continue
        visited.add(url)

        try:
            r = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")

            # Extract main content
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            text = re.sub(r"\n{3,}", "\n\n", text)

            if len(text.strip()) > 100:
                title = soup.find("title")
                docs.append({
                    "source": title.get_text() if title else url,
                    "content": text[:8000],  # cap per page
                    "type": "docs",
                    "url": url,
                })
                progress_bar.progress(min(len(docs) / MAX_PAGES, 0.99), text=f"Crawling: {url[:60]}...")

            # Find more links on the same domain
            for a in soup.find_all("a", href=True):
                href = urljoin(url, a["href"]).split("#")[0]
                if urlparse(href).netloc == domain and href not in visited:
                    to_visit.append(href)

        except Exception:
            continue

    return docs

# ── Chunking ───────────────────────────────────────────────────────────────────
def chunk_documents(docs: list[dict]) -> list[dict]:
    chunks = []
    for doc in docs:
        words = doc["content"].split()
        start = 0
        while start < len(words):
            end   = min(start + CHUNK_SIZE, len(words))
            text  = " ".join(words[start:end])
            if len(text.strip()) > 40:
                chunks.append({
                    "source":  doc["source"],
                    "text":    text,
                    "type":    doc["type"],
                    "url":     doc.get("url", ""),
                })
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

# ── FAISS index ────────────────────────────────────────────────────────────────
def build_index(chunks: list[dict]) -> faiss.IndexFlatIP:
    texts  = [c["text"] for c in chunks]
    embeds = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    index  = faiss.IndexFlatIP(embeds.shape[1])
    index.add(embeds.astype(np.float32))
    return index

def retrieve(question: str, chunks: list[dict], index, top_k: int = TOP_K) -> list[dict]:
    q_emb   = embedder.encode([question], normalize_embeddings=True).astype(np.float32)
    scores, ids = index.search(q_emb, top_k)
    return [{**chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i >= 0]

# ── Cache ──────────────────────────────────────────────────────────────────────
def cache_key(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()

def load_cache(key: str):
    path = os.path.join(CACHE_DIR, f"{key}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None

def save_cache(key: str, data: dict):
    path = os.path.join(CACHE_DIR, f"{key}.pkl")
    with open(path, "wb") as f:
        pickle.dump(data, f)

# ── Gemini answer ──────────────────────────────────────────────────────────────
def ask_gemini(question: str, context_chunks: list[dict], history: list, api_key: str) -> str:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        "gemini-1.5-flash",
        generation_config={"temperature": 0.15, "max_output_tokens": 1500},
    )

    context = "\n\n---\n\n".join([
        f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
    ])

    hist_text = ""
    if history:
        last = history[-4:]
        hist_text = "\n".join([
            f"{'User' if m['role']=='user' else 'Assistant'}: {m['content'][:300]}"
            for m in last
        ])

    prompt = f"""You are a senior software engineer and technical documentation expert.
Answer the developer's question using ONLY the provided context.
Be precise, technical, and reference specific files or sections when relevant.
If the answer isn't in the context, say so clearly — do not hallucinate.

INDEXED CONTEXT:
{context}

{"RECENT CONVERSATION:\n" + hist_text if hist_text else ""}

DEVELOPER QUESTION: {question}

Answer (be specific, cite sources, use code examples if relevant):"""

    return model.generate_content(prompt).text.strip()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Code Intelligence")
    st.markdown("---")

    st.markdown("### 🔑 Gemini API Key")
    api_key = st.text_input("Free Gemini API Key", type="password", placeholder="AIza...")
    if not api_key:
        st.info("🆓 Free at [aistudio.google.com](https://aistudio.google.com)")

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    top_k_val  = st.slider("Context chunks per query", 3, 10, TOP_K)
    show_ctx   = st.checkbox("Show retrieved context", value=False)

    st.markdown("---")
    st.markdown("### 📚 Index Sources")
    st.markdown("""
**GitHub Repos:**
```
https://github.com/owner/repo
```
**Docs Sites:**
```
https://docs.example.com
```
**Both work together** — index multiple sources and query across all of them at once.
    """)

    st.markdown("---")
    st.markdown("### 💡 Example Queries")
    example_qs = [
        "How does authentication work?",
        "What are the main API endpoints?",
        "How do I configure the database?",
        "What dependencies does this project use?",
        "How is error handling implemented?",
        "What is the project architecture?",
    ]
    for eq in example_qs:
        if st.button(f"❓ {eq}", key=f"eq_{eq[:10]}"):
            st.session_state["pending_q"] = eq

    if st.button("🗑️ Clear Chat"):
        st.session_state["messages"] = []
        st.rerun()

    if st.button("🗑️ Clear Index Cache"):
        import shutil
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        os.makedirs(CACHE_DIR, exist_ok=True)
        st.session_state.pop("index_data", None)
        st.success("Cache cleared!")

# ── Main UI ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🧠 Context-Augmented Code Intelligence</h1>
  <p>Index any GitHub repo or docs site → Ask developer questions → Get answers grounded in actual source code</p>
</div>
""", unsafe_allow_html=True)

# ── Index input ────────────────────────────────────────────────────────────────
st.markdown("### 📥 Index a Repository or Documentation Site")

col_url, col_type, col_btn = st.columns([3, 1, 1])
with col_url:
    source_url = st.text_input(
        "URL",
        placeholder="https://github.com/owner/repo  or  https://docs.yourproject.com",
        label_visibility="collapsed",
    )
with col_type:
    source_type = st.selectbox("Type", ["Auto-detect", "GitHub Repo", "Docs Site"], label_visibility="collapsed")
with col_btn:
    index_clicked = st.button("⚡ Index")

# ── Indexing ───────────────────────────────────────────────────────────────────
if "index_data" not in st.session_state:
    st.session_state["index_data"] = None

if index_clicked and source_url.strip():
    url = source_url.strip()
    key = cache_key(url)
    cached = load_cache(key)

    if cached:
        st.session_state["index_data"] = cached
        st.success(f"✅ Loaded from cache — {cached['stats']['chunks']} chunks, {cached['stats']['files']} sources")
    else:
        progress = st.progress(0, text="Starting indexing...")
        try:
            # Detect type
            is_github = "github.com" in url or source_type == "GitHub Repo"

            if is_github:
                docs = ingest_github_repo(url, progress)
            else:
                docs = ingest_docs_url(url, progress)

            if not docs:
                st.error("No content found. Check the URL and try again.")
                st.stop()

            progress.progress(0.8, text="Building vector index...")
            chunks = chunk_documents(docs)
            index  = build_index(chunks)

            data = {
                "chunks": chunks,
                "index":  index,
                "url":    url,
                "stats":  {
                    "files":  len(docs),
                    "chunks": len(chunks),
                    "type":   "GitHub" if is_github else "Docs",
                },
                "sources": [d["source"] for d in docs],
            }
            save_cache(key, data)
            st.session_state["index_data"] = data
            progress.progress(1.0, text="Done!")
            st.success(f"✅ Indexed {len(docs)} files → {len(chunks)} searchable chunks")

        except Exception as e:
            st.error(f"Indexing failed: {e}")

# ── Show index stats ───────────────────────────────────────────────────────────
idx_data = st.session_state.get("index_data")

if idx_data:
    stats = idx_data["stats"]
    s1, s2, s3, s4 = st.columns(4)
    labels = [
        (stats["files"],  "Files Indexed"),
        (stats["chunks"], "Searchable Chunks"),
        (stats["type"],   "Source Type"),
        ("Ready ✅",      "Status"),
    ]
    for col, (val, label) in zip([s1, s2, s3, s4], labels):
        with col:
            st.markdown(f'<div class="stat-card"><div class="stat-val">{val}</div><div class="stat-label">{label}</div></div>', unsafe_allow_html=True)

    with st.expander(f"📁 View {len(idx_data['sources'])} indexed sources"):
        for src in idx_data["sources"][:50]:
            st.markdown(f'<div class="indexed-item"><span>{src}</span></div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Chat interface ─────────────────────────────────────────────────────────
    st.markdown("### 💬 Ask the Codebase")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Render chat history
    for msg in st.session_state["messages"]:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="bubble-label" style="color:#818cf8;margin-left:4px;">YOU</div>'
                f'<div class="bubble-user">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            sources_html = "".join([
                f'<span class="source-pill">{s}</span>'
                for s in msg.get("sources", [])
            ])
            st.markdown(
                f'<div class="bubble-label" style="color:#22d3ee;margin-left:4px;">AGENT</div>'
                f'<div class="bubble-ai">{msg["content"]}'
                + (f'<div style="margin-top:10px;">{sources_html}</div>' if sources_html else "")
                + '</div>',
                unsafe_allow_html=True,
            )
            if show_ctx and "context" in msg:
                with st.expander(f"🔍 View {len(msg['context'])} retrieved chunks"):
                    for ctx in msg["context"]:
                        score_pct = int(ctx["score"] * 100)
                        st.markdown(f"**{ctx['source']}** *(relevance: {score_pct}%)*")
                        st.markdown(f'<div class="context-chunk">{ctx["text"][:400]}...</div>', unsafe_allow_html=True)

    # Question input
    pending = st.session_state.pop("pending_q", None)
    with st.form("chat_form", clear_on_submit=True):
        col_q, col_send = st.columns([5, 1])
        with col_q:
            question = st.text_input(
                "Question",
                value=pending or "",
                placeholder="How does the authentication flow work? / What does X function do? / Where is Y configured?",
                label_visibility="collapsed",
            )
        with col_send:
            send = st.form_submit_button("Ask ➤")

    if send and question.strip():
        if not api_key:
            st.error("⚠️ Add your free Gemini API key in the sidebar.")
        else:
            st.session_state["messages"].append({"role": "user", "content": question})
            with st.spinner("🔍 Searching codebase + generating answer..."):
                try:
                    relevant = retrieve(question, idx_data["chunks"], idx_data["index"], top_k=top_k_val)
                    answer   = ask_gemini(question, relevant, st.session_state["messages"][:-1], api_key)
                    unique_sources = list(dict.fromkeys([c["source"] for c in relevant]))[:4]
                    st.session_state["messages"].append({
                        "role":    "assistant",
                        "content": answer,
                        "sources": unique_sources,
                        "context": relevant,
                    })
                except Exception as e:
                    st.error(f"Query failed: {e}")
            st.rerun()

else:
    # Empty state
    st.markdown("""
<div style="text-align:center;padding:50px 20px;">
  <div style="font-size:64px;margin-bottom:16px;">🧠</div>
  <h3 style="color:#475569;">Index a repository or docs site to get started</h3>
  <p style="color:#334155;font-size:14px;max-width:580px;margin:0 auto 28px;">
    Paste any GitHub repo URL or documentation site above. The engine indexes all source files,
    builds a semantic vector index, and lets you query the entire codebase in plain English.
  </p>
</div>
""", unsafe_allow_html=True)

    cols = st.columns(3)
    demos = [
        ("🐍 Python repo", "github.com/owner/repo"),
        ("📦 npm package docs", "docs.npmjs.com/..."),
        ("☁️ Cloud SDK docs", "cloud.google.com/docs/..."),
    ]
    for col, (label, ex) in zip(cols, demos):
        with col:
            st.markdown(f'<div style="background:#080a14;border:1px solid #1a1a30;border-radius:8px;padding:14px;text-align:center;"><div style="color:#818cf8;font-weight:600;font-size:13px;">{label}</div><div style="color:#334155;font-size:11px;margin-top:4px;font-family:JetBrains Mono,monospace;">{ex}</div></div>', unsafe_allow_html=True)
