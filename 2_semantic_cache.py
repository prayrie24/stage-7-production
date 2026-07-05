"""
STAGE 7 -- SCRIPT 2: SEMANTIC CACHE
=====================================
Every LLM call costs money and takes ~3-8 seconds.
If users ask the SAME question (or very similar ones), why call
the LLM again? Just return the answer you already have!

SIMPLE CACHE (bad):
  Cache key = exact question text
  "What is RAG?" -> cache hit
  "What is RAG?" -> cache hit (same text)
  "Can you explain RAG?" -> CACHE MISS (different text, same meaning!)

SEMANTIC CACHE (smart):
  Cache key = embedding vector of the question
  "What is RAG?" -> embed -> store answer
  "Can you explain RAG?" -> embed -> cosine similarity 0.94 -> CACHE HIT!
  "Tell me about Retrieval Augmented Generation" -> similarity 0.91 -> HIT!

HOW IT WORKS:
  1. User sends question Q
  2. Embed Q into a vector (384 numbers)
  3. Compare against all cached embeddings using cosine similarity
  4. If best match > 0.88 threshold -> return cached answer (instant!)
  5. Else -> call LLM -> store {embedding, question, answer} in cache

REAL NUMBERS (typical production):
  - LLM call: $0.001 per query, 4 seconds
  - Cache hit: $0.000, 5 milliseconds
  - If 40% of queries are cache-hits -> 40% cost savings + 40% faster

USED IN:
  - GPTCache (open source)
  - Langchain's CacheBackedEmbeddings
  - Every major AI product at scale
"""
import json
import sqlite3
import time
import sys
import requests
import numpy as np
from sentence_transformers import SentenceTransformer

OLLAMA_URL  = "http://localhost:11434"
MODEL       = "qwen2.5:1.5b"
DB_PATH     = "cache.db"
THRESHOLD   = 0.88  # cosine similarity above this = cache hit
EMBED_MODEL = "all-MiniLM-L6-v2"


# ── Setup ──────────────────────────────────────────────────────
print("Loading embedding model (this takes a few seconds the first time)...")
embedder = SentenceTransformer(EMBED_MODEL)
print("  Embedding model ready.\n")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            question  TEXT NOT NULL,
            answer    TEXT NOT NULL,
            embedding TEXT NOT NULL,
            hits      INTEGER DEFAULT 0,
            created   TEXT
        )
    """)
    conn.commit()
    conn.close()


def embed(text: str) -> list[float]:
    return embedder.encode(text).tolist()


def cosine_similarity(a: list, b: list) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ── Cache lookup ───────────────────────────────────────────────
def cache_lookup(question: str) -> tuple[str | None, float]:
    """Return (cached_answer, similarity) if cache hit, else (None, 0.0)."""
    q_embedding = embed(question)

    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT id, question, answer, embedding FROM cache").fetchall()
    conn.close()

    if not rows:
        return None, 0.0

    best_score = 0.0
    best_row   = None

    for row_id, q_text, answer, embedding_json in rows:
        cached_emb = json.loads(embedding_json)
        score      = cosine_similarity(q_embedding, cached_emb)
        if score > best_score:
            best_score = score
            best_row   = (row_id, answer)

    if best_score >= THRESHOLD and best_row:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("UPDATE cache SET hits = hits + 1 WHERE id = ?", (best_row[0],))
        conn.commit()
        conn.close()
        return best_row[1], best_score

    return None, best_score


# ── Cache store ────────────────────────────────────────────────
def cache_store(question: str, answer: str):
    q_embedding = embed(question)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO cache (question, answer, embedding, created) VALUES (?, ?, ?, datetime('now'))",
        (question, answer, json.dumps(q_embedding)),
    )
    conn.commit()
    conn.close()


# ── LLM call ──────────────────────────────────────────────────
def call_llm(question: str) -> str:
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": MODEL, "prompt": question, "stream": False},
    )
    return r.json()["response"].strip()


# ── Cached LLM call (the main function to use in production) ──
def ask(question: str) -> tuple[str, str, float]:
    """
    Returns (answer, source, similarity_score).
    source is either 'CACHE' or 'LLM'.
    """
    t0 = time.time()

    cached, score = cache_lookup(question)
    if cached:
        elapsed = (time.time() - t0) * 1000
        return cached, f"CACHE HIT ({score:.2f} similarity, {elapsed:.0f}ms)", score

    answer  = call_llm(question)
    elapsed = (time.time() - t0) * 1000
    cache_store(question, answer)
    return answer, f"LLM CALL ({elapsed:.0f}ms, cached for next time)", 0.0


# ── Print cache stats ─────────────────────────────────────────
def print_cache_stats():
    conn  = sqlite3.connect(DB_PATH)
    rows  = conn.execute("SELECT question, hits, created FROM cache ORDER BY hits DESC").fetchall()
    count = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
    conn.close()

    print(f"\n  Cache has {count} stored answers:")
    for q, hits, created in rows:
        print(f"    [{hits} hits] {q[:55]}")


# ═══════════════════════════════════════════════════════
#  DEMO
# ═══════════════════════════════════════════════════════
print("=" * 60)
print("  SCRIPT 2: SEMANTIC CACHE")
print(f"  Similarity threshold: {THRESHOLD} (above = cache hit)")
print("=" * 60)

init_db()

# Round 1: Fresh questions (all go to LLM)
print("\n[ROUND 1] First time asking -- all go to the LLM\n")
first_questions = [
    "What is a vector database?",
    "Explain what RAG means in AI.",
    "What is QLoRA used for?",
]

for q in first_questions:
    print(f"  Q: {q}")
    answer, source, _ = ask(q)
    print(f"  A: {answer[:100]}...")
    print(f"  -> {source}\n")

# Round 2: Similar questions (should all be cache hits)
print("[ROUND 2] Similar questions asked again -- watch for cache hits!\n")
similar_questions = [
    "Can you explain what a vector database is?",     # similar to Q1
    "What does RAG stand for in machine learning?",   # similar to Q2
    "Tell me about QLoRA fine-tuning.",               # similar to Q3
]

for q in similar_questions:
    print(f"  Q: {q}")
    answer, source, score = ask(q)
    print(f"  A: {answer[:100]}...")
    print(f"  -> {source}\n")

print_cache_stats()

# Interactive section
print("\n" + "=" * 60)
print("  YOUR TURN -- ask anything. Repeated/similar = cache hit!")
print("  Type 'stats' to see cache, 'quit' to exit.\n")

while True:
    try:
        question = input("YOU > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")
        sys.exit(0)
    if question.lower() in ("quit", "exit"):
        print("Bye!")
        break
    if question.lower() == "stats":
        print_cache_stats()
        continue
    if not question:
        continue

    answer, source, _ = ask(question)
    print(f"AI  > {answer[:200]}")
    print(f"      [{source}]\n")
