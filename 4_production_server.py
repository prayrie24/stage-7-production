"""
STAGE 7 -- SCRIPT 4: PRODUCTION API SERVER
==========================================
This brings together everything from Scripts 1-3 into a real
HTTP API server using FastAPI -- the same framework from Stage 0.

ENDPOINTS:
  POST /chat          -- chat with streaming response + all protections
  POST /chat/simple   -- same but returns full response (no streaming)
  GET  /stats         -- cache stats, rate limit status, token usage

PRODUCTION FEATURES COMBINED:
  1. STREAMING      -- tokens appear as they generate (Script 1)
  2. SEMANTIC CACHE -- skip LLM if similar question was already asked (Script 2)
  3. GUARDRAILS     -- block PII, injection, off-topic before LLM (Script 3)
  4. RATE LIMITING  -- max 5 requests per minute per IP address
  5. COST TRACKER   -- estimate total tokens used and cost so far

HOW TO RUN:
  python 4_production_server.py
  Then open: http://localhost:8000/docs

HOW TO TEST:
  In a second terminal, run:
    curl -X POST http://localhost:8000/chat/simple \
         -H "Content-Type: application/json" \
         -d '{"question": "What is RAG?"}'

  Or open http://localhost:8000/docs in your browser (Swagger UI)
"""
import time
import json
import sqlite3
import re
import sys
import threading
import requests as http_requests
import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# ── Config ──────────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434"
MODEL        = "qwen2.5:1.5b"
DB_PATH      = "prod_cache.db"
THRESHOLD    = 0.88
RATE_LIMIT   = 5    # max requests per minute per IP
COST_PER_1K  = 0.0  # $0 since we use Ollama locally (would be ~$0.002 for GPT-4o)

# ── FastAPI app ──────────────────────────────────────────────────
app = FastAPI(
    title="Stage 7 Production AI API",
    description="Streaming + caching + guardrails + rate limiting",
    version="1.0.0",
)

# ── Global state ─────────────────────────────────────────────────
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model ready.")

rate_limit_store: dict[str, list[float]] = defaultdict(list)
rate_limit_lock  = threading.Lock()
total_tokens     = 0
total_llm_calls  = 0
total_cache_hits = 0


# ── DB setup ─────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            question  TEXT,
            answer    TEXT,
            embedding TEXT,
            hits      INTEGER DEFAULT 0,
            created   TEXT
        )
    """)
    conn.commit()
    conn.close()


# ── Embeddings + cache ────────────────────────────────────────────
def embed(text: str) -> list:
    return embedder.encode(text).tolist()

def cosine_sim(a, b) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def cache_lookup(question: str):
    q_emb = embed(question)
    conn  = sqlite3.connect(DB_PATH)
    rows  = conn.execute("SELECT id, answer, embedding FROM cache").fetchall()
    conn.close()
    best_score, best = 0.0, None
    for row_id, answer, emb_json in rows:
        score = cosine_sim(q_emb, json.loads(emb_json))
        if score > best_score:
            best_score, best = score, (row_id, answer)
    if best_score >= THRESHOLD and best:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("UPDATE cache SET hits = hits + 1 WHERE id = ?", (best[0],))
        conn.commit()
        conn.close()
        return best[1], best_score
    return None, 0.0

def cache_store(question: str, answer: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO cache (question, answer, embedding, created) VALUES (?,?,?,?)",
        (question, answer, json.dumps(embed(question)), datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


# ── Guardrails ─────────────────────────────────────────────────────
PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "phone": r"\b(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
}
INJECTION_PHRASES = [
    "ignore previous instructions", "ignore all instructions",
    "you are now", "pretend you are", "jailbreak", "dan mode",
]
ON_TOPIC = [
    "ai", "llm", "model", "rag", "embedding", "vector", "token",
    "fine-tun", "neural", "training", "inference", "prompt", "agent",
    "python", "api", "code", "machine learning", "transformer",
    "what", "how", "explain", "difference", "why", "when",
]

def run_guardrails(text: str) -> tuple[bool, str]:
    if len(text.split()) < 2:
        return False, "Question too short."
    if len(text.split()) > 400:
        return False, "Question too long (max 400 words)."
    for ptype, pat in PII_PATTERNS.items():
        if re.search(pat, text, re.IGNORECASE):
            return False, f"Contains {ptype}. Do not share personal information."
    text_lower = text.lower()
    for phrase in INJECTION_PHRASES:
        if phrase in text_lower:
            return False, "Possible prompt injection detected."
    if not any(kw in text_lower for kw in ON_TOPIC):
        return False, "Off-topic. This assistant only answers AI engineering questions."
    return True, "OK"


# ── Rate limiter ────────────────────────────────────────────────────
def is_rate_limited(ip: str) -> tuple[bool, int]:
    now = time.time()
    with rate_limit_lock:
        timestamps = [t for t in rate_limit_store[ip] if now - t < 60]
        rate_limit_store[ip] = timestamps
        if len(timestamps) >= RATE_LIMIT:
            wait = int(60 - (now - timestamps[0]))
            return True, wait
        rate_limit_store[ip].append(now)
        return False, 0


# ── LLM calls ───────────────────────────────────────────────────────
def count_tokens(text: str) -> int:
    return max(1, len(text) // 4)

def call_llm_full(question: str) -> str:
    global total_tokens, total_llm_calls
    r = http_requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": MODEL, "prompt": question, "stream": False},
    )
    answer = r.json()["response"].strip()
    total_tokens  += count_tokens(question) + count_tokens(answer)
    total_llm_calls += 1
    return answer

def stream_llm(question: str):
    global total_tokens, total_llm_calls
    r = http_requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": MODEL, "prompt": question, "stream": True},
        stream=True,
    )
    full = ""
    for line in r.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)
        token = chunk.get("response", "")
        full += token
        yield token
        if chunk.get("done"):
            break
    total_tokens  += count_tokens(question) + count_tokens(full)
    total_llm_calls += 1
    cache_store(question, full)


# ── Request model ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str


# ═══════════════════════════════════════════════════════
#  ENDPOINTS
# ═══════════════════════════════════════════════════════

@app.post("/chat", summary="Chat with streaming response")
async def chat_streaming(body: ChatRequest, request: Request):
    """
    Streaming endpoint. Tokens appear in real time.
    All production features active: guardrails, cache, rate limit.
    """
    ip = request.client.host

    # Rate limit
    limited, wait = is_rate_limited(ip)
    if limited:
        raise HTTPException(429, f"Rate limit exceeded. Wait {wait}s.")

    # Guardrails
    ok, reason = run_guardrails(body.question)
    if not ok:
        raise HTTPException(400, reason)

    # Cache check
    global total_cache_hits
    cached, score = cache_lookup(body.question)
    if cached:
        total_cache_hits += 1
        def cache_stream():
            yield cached
        return StreamingResponse(cache_stream(), media_type="text/plain",
                                 headers={"X-Cache": f"HIT ({score:.2f})"})

    # Stream from LLM
    return StreamingResponse(
        stream_llm(body.question),
        media_type="text/plain",
        headers={"X-Cache": "MISS"},
    )


@app.post("/chat/simple", summary="Chat with full response (no streaming)")
async def chat_simple(body: ChatRequest, request: Request):
    """Returns the complete response at once. Easier to test with curl."""
    ip = request.client.host

    limited, wait = is_rate_limited(ip)
    if limited:
        raise HTTPException(429, f"Rate limit exceeded. Wait {wait}s.")

    ok, reason = run_guardrails(body.question)
    if not ok:
        raise HTTPException(400, {"error": reason})

    global total_cache_hits
    cached, score = cache_lookup(body.question)
    if cached:
        total_cache_hits += 1
        return {"answer": cached, "cache": f"HIT ({score:.2f} similarity)", "model": MODEL}

    answer = call_llm_full(body.question)
    cache_store(body.question, answer)
    return {"answer": answer, "cache": "MISS", "model": MODEL}


@app.get("/stats", summary="Server stats: cache, rate limits, token usage")
async def stats():
    conn  = sqlite3.connect(DB_PATH)
    count = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
    hits  = conn.execute("SELECT SUM(hits) FROM cache").fetchone()[0] or 0
    conn.close()

    rate_info = {}
    now = time.time()
    with rate_limit_lock:
        for ip, timestamps in rate_limit_store.items():
            recent = [t for t in timestamps if now - t < 60]
            rate_info[ip] = f"{len(recent)}/{RATE_LIMIT} requests in last 60s"

    return {
        "cache": {
            "stored_answers": count,
            "total_cache_hits": hits,
            "cache_hit_rate": f"{hits / max(1, hits + total_llm_calls) * 100:.0f}%",
        },
        "llm": {
            "total_calls": total_llm_calls,
            "total_tokens_estimated": total_tokens,
            "cost_usd": f"${total_tokens / 1000 * COST_PER_1K:.4f} (Ollama is free!)",
        },
        "rate_limits": rate_info,
        "model": MODEL,
    }


@app.get("/", summary="API info")
async def root():
    return {
        "name":      "Stage 7 Production AI API",
        "endpoints": ["/chat (POST, streaming)", "/chat/simple (POST)", "/stats (GET)", "/docs (Swagger UI)"],
        "features":  ["streaming", "semantic cache", "guardrails", "rate limiting", "cost tracking"],
    }


# ═══════════════════════════════════════════════════════
#  STARTUP
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn

    init_db()

    print()
    print("=" * 60)
    print("  SCRIPT 4: PRODUCTION SERVER")
    print("=" * 60)
    print()
    print("  Server URL     : http://localhost:8000")
    print("  Swagger UI     : http://localhost:8000/docs")
    print()
    print("  Test commands (run in a second terminal):")
    print()
    print('  curl -X POST http://localhost:8000/chat/simple \\')
    print('       -H "Content-Type: application/json" \\')
    print('       -d \'{\"question\": \"What is RAG?"}\'')
    print()
    print('  curl http://localhost:8000/stats')
    print()
    print("  Press Ctrl+C to stop the server.")
    print("=" * 60)
    print()

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
