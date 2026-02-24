"""One-off script to verify Groq API connectivity. Run from repo root: python scripts/test_groq.py"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY or GROQ_API_KEY == "gsk_your_groq_api_key_here":
    print("FAIL: GROQ_API_KEY not set or still placeholder. Set it in .env")
    exit(1)

from groq import Groq

client = Groq(api_key=GROQ_API_KEY)
completion = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": "Reply with exactly: Groq OK"}],
    temperature=0,
    max_completion_tokens=32,
)
text = (completion.choices[0].message.content or "").strip()
print("Response:", repr(text))
if "ok" in text.lower() or "groq" in text.lower():
    print("PASS: Groq API is reachable and responding.")
else:
    print("WARN: Got a response but it doesn't look like the expected echo.")
