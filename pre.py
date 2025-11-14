import os
import io
import json
import faiss
import threading
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
from pathlib import Path
#import line     -------------------------------  pip install faiss-cpu sentence-transformers transformers scikit-learn pandas fastapi uvicorn python-multipart
# --------------------------- Configuration ---------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # sentence-transformers
HF_GENERATION_MODEL = "google/flan-t5-small"  # small text-to-text model
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBED_DIM = 384  # for all-MiniLM-L6-v2
INDEX_DIR = Path("./rag_index")
INDEX_DIR.mkdir(exist_ok=True)
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadatas.json"
TFIDF_PATH = INDEX_DIR / "tfidf.npz"

# --------------------------- Globals / State ---------------------------
app = FastAPI(title="E-Commerce RAG Support Demo")
lock = threading.Lock()

# Embedding model
embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# HF Generation pipeline (text2text)
generator = pipeline("text2text-generation", model=HF_GENERATION_MODEL, device=-1, truncation=True)

# In-memory memory store: user_id -> list of messages (simple buffer)
MEMORY_STORE: Dict[str, List[Dict[str, str]]] = {}

# FAISS index and metadata
faiss_index: Optional[faiss.IndexFlatIP] = None
metadatas: List[Dict[str, Any]] = []
embeddings_matrix = None

# TF-IDF for keyword retrieval (simple hybrid)
tfidf_vectorizer: Optional[TfidfVectorizer] = None
tfidf_matrix = None

# Sample product DB for tools
PRODUCT_DB = {
    "iPhone 15": {"stock": 50, "specs": "iPhone 15: 6.1-inch, A16, 128GB"},
    "Laptop Pro": {"stock": 5, "specs": "Laptop Pro: 16GB RAM, 512GB SSD"},
    "Headphones X": {"stock": 0, "specs": "Headphones X: Noise-cancelling"},
}

# --------------------------- Utilities ---------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    out = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = min(start + chunk_size, len(text))
        out.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(0, end - overlap)
    return [c for c in out if c]


def build_embeddings(docs: List[str]):
    """Return numpy array of embeddings (L2-normalized for cosine via dot product)."""
    embs = embed_model.encode(docs, show_progress_bar=False, convert_to_numpy=True)
    # normalize for cosine as faiss inner-product
    import numpy as np
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
    embs = embs / norms
    return embs


def save_index():
    global faiss_index, metadatas, tfidf_vectorizer, tfidf_matrix
    if faiss_index is None:
        return
    faiss.write_index(faiss_index, str(FAISS_INDEX_PATH))
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadatas, f, ensure_ascii=False, indent=2)
    # save TF-IDF (we'll re-fit on ingest; persisting is optional)


def load_index():
    global faiss_index, metadatas
    if FAISS_INDEX_PATH.exists() and METADATA_PATH.exists():
        faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadatas = json.load(f)


# --------------------------- Ingestion & Indexing ---------------------------

def ingest_dataframe(df: pd.DataFrame):
    """Expect columns: id,user_id,conversation,date"""
    global faiss_index, metadatas, embeddings_matrix, tfidf_vectorizer, tfidf_matrix
    docs = []
    doc_metas = []
    for _, row in df.iterrows():
        conv = str(row.get("conversation", ""))
        chunks = chunk_text(conv)
        for i, c in enumerate(chunks):
            docs.append(c)
            meta = {
                "source_id": row.get("id"),
                "user_id": row.get("user_id"),
                "date": row.get("date"),
                "chunk_index": i,
            }
            doc_metas.append(meta)

    if not docs:
        raise ValueError("No documents to index")

    import numpy as np
    # embeddings
    embs = build_embeddings(docs)

    # build FAISS index (inner product on normalized vectors -> cosine)
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    # build TF-IDF matrix for keyword-like retrieval
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_mat = tfidf.fit_transform(docs)

    # persist to global
    with lock:
        global_embeddings = embs
        # assign globals
        faiss_index = index
        metadatas = doc_metas
        embeddings_matrix = embs
        tfidf_vectorizer = tfidf
        tfidf_matrix = tfidf_mat

    save_index()
    print(f"Indexed {len(docs)} chunks")


# --------------------------- Hybrid Retriever ---------------------------

def hybrid_retrieve(query: str, top_k: int = 5, weight_vector: float = 0.7, weight_kw: float = 0.3) -> List[Dict[str, Any]]:
    """Return top_k docs combining FAISS vector similarity and TF-IDF keyword similarity.
    weight_vector + weight_kw should sum to 1 (or will be normalized).
    """
    if faiss_index is None:
        raise ValueError("Index is empty. Ingest data first.")
    import numpy as np
    # embed query
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-12)

    # FAISS search (inner product)
    D, I = faiss_index.search(q_emb.astype('float32'), top_k)
    faiss_scores = D[0]
    faiss_idxs = I[0]

    # TF-IDF similarity
    kw_scores = None
    if tfidf_vectorizer is not None and tfidf_matrix is not None:
        q_tfidf = tfidf_vectorizer.transform([query])
        kw_sim = cosine_similarity(q_tfidf, tfidf_matrix)[0]
        # get top candidates by kw
        kw_idxs = kw_sim.argsort()[::-1][:top_k]
        kw_scores = kw_sim
    else:
        kw_scores = [0] * len(metadatas)

    # combine scores for the union of candidate indices
    candidate_set = set(list(faiss_idxs))
    # add top keyword candidates too
    if tfidf_vectorizer is not None:
        candidate_set.update(list(kw_scores.argsort()[::-1][:top_k]))

    combined = []
    for idx in candidate_set:
        v_score = 0.0
        k_score = 0.0
        if idx in faiss_idxs:
            # find position
            pos = list(faiss_idxs).index(int(idx))
            v_score = float(faiss_scores[pos])
        if tfidf_vectorizer is not None:
            k_score = float(kw_scores[int(idx)])
        # normalize (simple) — both are already in [-1,1] or [0,1]
        score = weight_vector * v_score + weight_kw * k_score
        combined.append({"index": int(idx), "score": score, "v_score": v_score, "k_score": k_score, "text": metadatas[int(idx)].get("text_preview", None)})

    # sort
    combined = sorted(combined, key=lambda x: x["score"], reverse=True)[:top_k]
    # attach text and metadata
    results = []
    for c in combined:
        idx = c["index"]
        results.append({
            "score": c["score"],
            "v_score": c["v_score"],
            "k_score": c["k_score"],
            "text": read_chunk_text(idx),
            "meta": metadatas[idx],
            "index": idx,
        })
    return results


def read_chunk_text(idx: int) -> str:
    # Because we don't store original texts in metadatas to avoid big JSON, we keep them in memory in embeddings_matrix context
    # For simplicity we will reconstruct from TF-IDF vectorizer's vocabulary by finding the original doc text isn't stored — so instead we will store docs as part of metadatas at ingest
    try:
        return metadatas[idx].get("text", "")
    except Exception:
        return ""


# --------------------------- Tools ---------------------------

def inventory_checker(product_query: str) -> str:
    # naive matching
    for product in PRODUCT_DB:
        if product.lower() in product_query.lower():
            p = PRODUCT_DB[product]
            return f"Inventory Check -> {product}: {p['stock']} units available."
    return "Inventory Check -> No exact product match found in catalog."


def product_specs(product_query: str) -> str:
    for product in PRODUCT_DB:
        if product.lower() in product_query.lower():
            return f"Product Specs -> {product}: {PRODUCT_DB[product]['specs']}"
    return "Product Specs -> No specs found for query."


def call_tools(question: str, context: str) -> str:
    # simple triggers
    out = []
    if "iphone" in question.lower() or "iphone" in context.lower():
        out.append(inventory_checker("iPhone 15"))
        out.append(product_specs("iPhone 15"))
    if "laptop" in question.lower() or "laptop" in context.lower():
        out.append(inventory_checker("Laptop Pro"))
    if "headphone" in question.lower() or "headphone" in context.lower():
        out.append(inventory_checker("Headphones X"))
    return "\n".join(out)


# --------------------------- Prompting & Chain ---------------------------

def build_prompt(context_docs: List[Dict[str, Any]], chat_history: List[Dict[str, str]], question: str) -> str:
    # context_docs: list of {'text','meta','score'}
    context_texts = []
    for i, d in enumerate(context_docs):
        preview = d.get("text", "")
        meta = d.get("meta", {})
        context_texts.append(f"[{i}] (score={d.get('score',0):.3f}) {preview} (meta={meta})")
    context_block = "\n".join(context_texts) if context_texts else "(no retrieved context)"

    history_lines = []
    for turn in chat_history[-10:]:
        who = turn.get("role", "user")
        text = turn.get("text", "")
        history_lines.append(f"{who}: {text}")
    history_block = "\n".join(history_lines) if history_lines else "(no conversation history)"

    prompt = f"You are a helpful e-commerce customer support assistant. Use retrieved context and customer memory to answer briefly.\n\nRETRIEVED CONTEXT:\n{context_block}\n\nCONVERSATION HISTORY:\n{history_block}\n\nQUESTION:\n{question}\n\nProvide a short, actionable reply. If relevant, mention recommended next steps (refund, exchange, tracking).\n" 
    return prompt


def call_llm(prompt: str, max_length: int = 256) -> str:
    # Using text2text generator; truncate prompt if too long
    # flan-t5 expects an input that reads like an instruction
    out = generator(prompt, max_length=max_length, do_sample=False)
    if isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict):
        return out[0].get("generated_text")
    if isinstance(out, str):
        return out
    return str(out)


# --------------------------- Memory ---------------------------

def get_user_memory(user_id: str) -> List[Dict[str, str]]:
    return MEMORY_STORE.setdefault(user_id, [])


def append_user_memory(user_id: str, role: str, text: str):
    mem = get_user_memory(user_id)
    mem.append({"role": role, "text": text})


def reset_user_memory(user_id: Optional[str] = None):
    if user_id:
        MEMORY_STORE.pop(user_id, None)
    else:
        MEMORY_STORE.clear()


# --------------------------- FastAPI Models ---------------------------
class QueryPayload(BaseModel):
    input: str
    user_id: Optional[str] = "anonymous"
    top_k: Optional[int] = 5


class IngestResponse(BaseModel):
    message: str
    indexed_chunks: int


# --------------------------- Endpoints ---------------------------

@app.post("/ingest", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """Ingest CSV or TXT uploaded file. CSV should have columns id,user_id,conversation,date"""
    content = await file.read()
    s = content.decode("utf-8")
    # try CSV first
    try:
        df = pd.read_csv(io.StringIO(s))
    except Exception:
        # treat as free-form text: each line a conversation
        lines = [l.strip() for l in s.splitlines() if l.strip()]
        rows = []
        for i, line in enumerate(lines):
            rows.append({"id": i + 1, "user_id": "unknown", "conversation": line, "date": "unknown"})
        df = pd.DataFrame(rows)

    # ensure conversation column exists
    if "conversation" not in df.columns:
        # try inference
        if df.shape[1] == 1:
            df = df.rename(columns={df.columns[0]: "conversation"})
        else:
            raise HTTPException(status_code=400, detail="CSV must contain a 'conversation' column or be single-column text")

    # ingest
    # store text in metadatas for retrieval preview
    global metadatas
    docs = []
    for _, row in df.iterrows():
        conv = str(row.get("conversation", ""))
        chunks = chunk_text(conv)
        for i, c in enumerate(chunks):
            docs.append({"text": c, "meta": {"source_id": row.get("id"), "user_id": row.get("user_id"), "date": row.get("date"), "chunk_index": i}})

    if not docs:
        raise HTTPException(status_code=400, detail="No documents found to ingest")

    # prepare DataFrame for ingest_dataframe convenience
    ingest_df_rows = []
    for d in docs:
        ingest_df_rows.append({"id": d["meta"]["source_id"], "user_id": d["meta"]["user_id"], "conversation": d["text"], "date": d["meta"]["date"]})
    ingest_df = pd.DataFrame(ingest_df_rows)

    # perform ingest
    try:
        ingest_dataframe(ingest_df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")

    # store original doc text in metadatas for readability
    # Note: ingest_dataframe already created metadatas, but we want full text present
    for i, row in enumerate(ingest_df_rows):
        if i < len(metadatas):
            metadatas[i]["text"] = row["conversation"]

    return {"message": "Ingested and indexed", "indexed_chunks": len(metadatas)}


@app.post("/query")
async def query(payload: QueryPayload):
    if faiss_index is None:
        raise HTTPException(status_code=400, detail="Index empty. First /ingest some data.")

    question = payload.input
    user_id = payload.user_id or "anonymous"
    top_k = payload.top_k or 5

    # 1) retrieve
    try:
        retrieved = hybrid_retrieve(question, top_k=top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    # 2) load memory (last messages)
    chat_history = get_user_memory(user_id)

    # 3) build prompt
    prompt = build_prompt(retrieved, chat_history, question)
    print("-- PROMPT to LLM --")
    print(prompt[:2000])

    # 4) call LLM
    try:
        llm_out = call_llm(prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM call failed: {e}")

    # 5) conditional tool enrichment
    tool_out = call_tools(question, "\n".join([d.get("text", "") for d in retrieved]))
    enriched = llm_out
    if tool_out:
        enriched = enriched.strip() + "\n\n" + tool_out

    # 6) append to memory
    append_user_memory(user_id, "user", question)
    append_user_memory(user_id, "assistant", enriched)

    # 7) respond with sources (preview)
    sources = [{"index": r["index"], "score": r["score"], "meta": r["meta"], "preview": (r["text"][:300] + ("..." if len(r["text"])>300 else ""))} for r in retrieved]

    return {"answer": enriched, "sources": sources, "debug": {"llm_raw": llm_out, "tool_output": tool_out}}


@app.get("/status")
async def status():
    return {"indexed_chunks": len(metadatas), "users_in_memory": list(MEMORY_STORE.keys())}


@app.post("/reset_memory")
async def reset_memory(payload: Dict[str, Any]):
    user_id = payload.get("user_id")
    reset_user_memory(user_id)
    return {"message": "memory reset", "user_id": user_id}


# --------------------------- Bootstrap sample data if not present ---------------------------
SAMPLE_CSV = """id,user_id,conversation,date
1,Sarah123,"Customer: Hi, my iPhone 15 order #12345 is delayed. Rep: Checking... It's shipping tomorrow. Pref email updates? Customer: Yes, email me.",2025-10-01
2,Alex456,"Customer: Laptop Pro won't charge. Rep: Similar issue—try reset. Returned before? Customer: Yes, sizing on shirt. Rep: Refund processed, eco-packaging next time? Customer: Yes.",2025-10-02
3,John789,"Customer: Return policy for T-Shirt? Rep: 30 days, free label. Stock low on alternatives. Customer: Okay, send iPhone 15 instead? Rep: In stock, yes.",2025-10-03
4,Sarah123,"Customer: Update on iPhone? Rep: Shipped! Tracking: XYZ. As per pref, emailed details.",2025-10-04
5,Bob101,"Customer: Faulty headphones—exchange? Rep: Policy: Yes, but check inventory first. Out of stock, refund? Customer: Refund fine.",2025-10-05
6,Alex456,"Customer: Eco-packaging for next order? Rep: Noted in profile—will apply to Laptop Pro shipment.",2025-10-06
"""


def bootstrap_sample():
    if len(metadatas) == 0:
        df = pd.read_csv(io.StringIO(SAMPLE_CSV))
        ingest_dataframe(df)
        # make sure text stored
        for i, row in df.iterrows():
            # for each chunk, find matching metadatas entry and set text
            pass


# bootstrap on start
try:
    load_index()
    if faiss_index is None:
        print("No existing index found—bootstrapping sample data")
        bootstrap_sample()
except Exception as e:
    print("Bootstrap/load failed:", e)


if __name__ == "__main__":
    print("Run with: uvicorn ecommerce_rag_app:app --reload --port 8000")
