# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

Fusion Fury Forge is a single-process Python/Gradio app (`main.py`) that fuses dormant code snippets via Groq LLM. No databases, Docker, or build steps required.

### Running the app

```bash
python3 main.py
# → Gradio UI at http://0.0.0.0:7860
```

The app works without a `GROQ_API_KEY` but LLM calls return placeholder text. Set `GROQ_API_KEY` in `.env` for full functionality.

### Running tests

```bash
python3 -m pytest tests/ -v
```

All 29 tests are fully mocked — no API keys needed. Tests import directly from `main.py`.

### Gotchas

- **`requirements.txt` is intentionally empty** (Vercel serverless). Use `requirements-full.txt` for local dev dependencies.
- **`main.py` contains two concatenated app versions.** The second version (starting around line 805) redefines module-level globals and is the one that actually runs. Tests target the second version's exports.
- **`python` is not available** — use `python3` instead.
- **`~/.local/bin` must be on `PATH`** for pip-installed scripts (gradio, uvicorn, etc.) to be found.
