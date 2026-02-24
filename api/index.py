# api/index.py - Vercel serverless entry point
# Imports the ASGI app from main.py for Vercel deployment
from main import app  # noqa: F401 — re-exported for Vercel Python runtime
