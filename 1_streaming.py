"""
STAGE 7 -- SCRIPT 1: STREAMING LLM RESPONSES
=============================================
Have you noticed how ChatGPT types out answers word by word
instead of making you wait 10 seconds for the full response?

That is STREAMING -- the LLM sends each word (token) to you
as soon as it generates it, instead of waiting to finish.

WHY STREAMING MATTERS IN PRODUCTION:
  Without streaming:
    User waits 8 seconds staring at a blank screen -> bad experience
    User thinks the app is broken and refreshes
  With streaming:
    User sees the first word in 0.3 seconds -> feels responsive
    User reads along as the answer builds up -> engaged

HOW IT WORKS TECHNICALLY:
  Ollama returns newline-delimited JSON (NDJSON):
    {"response": "The", "done": false}
    {"response": " quick", "done": false}
    {"response": " brown", "done": false}
    ...
    {"response": ".", "done": true, "total_duration": 4200000000}

  We read each line, extract the token, and print it immediately.
  Python's print(..., end="", flush=True) is the key --
    end=""   means no newline after each token
    flush=True means send it to the screen immediately, do not buffer

THIS PATTERN IS USED IN:
  - ChatGPT, Claude, Gemini (all streaming to your browser)
  - Any AI chat app that feels "alive"
  - FastAPI StreamingResponse (we use it in Script 4)
"""
import requests
import json
import time
import sys

OLLAMA_URL = "http://localhost:11434"
MODEL      = "qwen2.5:1.5b"


# ── Non-streaming (old way) ────────────────────────────────────
def call_llm_blocking(prompt: str) -> str:
    """Wait for the ENTIRE response before returning anything."""
    t0 = time.time()
    r  = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": MODEL, "prompt": prompt, "stream": False},
    )
    elapsed = time.time() - t0
    print(f"  [waited {elapsed:.1f}s before seeing anything]")
    return r.json()["response"].strip()


# ── Streaming (new way) ────────────────────────────────────────
def call_llm_streaming(prompt: str) -> str:
    """Print each token as it arrives. Return the full response."""
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": MODEL, "prompt": prompt, "stream": True},
        stream=True,
    )

    full_response = ""
    t0            = time.time()
    first_token   = None

    for line in r.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)
        token = chunk.get("response", "")

        if token and first_token is None:
            first_token = time.time() - t0

        print(token, end="", flush=True)
        full_response += token

        if chunk.get("done"):
            total = time.time() - t0
            stats = chunk  # contains timing info
            print(f"\n\n  [First token in {first_token:.2f}s | Total {total:.1f}s]")
            break

    return full_response


# ═══════════════════════════════════════════════════════
#  DEMO
# ═══════════════════════════════════════════════════════
print("=" * 60)
print("  SCRIPT 1: STREAMING LLM RESPONSES")
print("=" * 60)

DEMO_PROMPT = "Explain what a vector database is in 4-5 sentences."

# --- Part 1: Non-streaming ---
print("\n[PART 1] NON-STREAMING (old way)")
print("  You wait for the FULL response before seeing anything...\n")
print(f"  Prompt: {DEMO_PROMPT}\n")
print("  Response:")
result = call_llm_blocking(DEMO_PROMPT)
print("  " + result[:200])

# --- Part 2: Streaming ---
print("\n" + "=" * 60)
print("[PART 2] STREAMING (modern way)")
print("  Tokens appear AS THEY ARE GENERATED...\n")
print(f"  Prompt: {DEMO_PROMPT}\n")
print("  Response: ", end="", flush=True)
call_llm_streaming(DEMO_PROMPT)

# --- Part 3: Interactive streaming chat ---
print("\n" + "=" * 60)
print("[PART 3] YOUR TURN -- streaming chat")
print("  Watch your answer build up token by token.")
print("  Type 'quit' to exit.\n")

while True:
    try:
        question = input("YOU > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")
        sys.exit(0)
    if question.lower() in ("quit", "exit"):
        print("Bye!")
        break
    if not question:
        continue
    print("AI  > ", end="", flush=True)
    call_llm_streaming(question)
    print()
