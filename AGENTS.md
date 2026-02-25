# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

Fusion Fury Forge is a Python-only Gradio application that excavates dormant GitHub repos/local folders and fuses code snippets via LLM. See `README.md` for full details.

### Running the app

```bash
python3 main.py
# → Gradio UI at http://localhost:7860
```

### Running tests

```bash
python3 -m pytest tests/ -v
```

All 29 tests are fully mocked — no API keys or external services needed.

### Key caveats

- **`main.py` contains two concatenated app versions.** Lines 1–804 are the Ollama-based LangGraph workflow (used when running `python3 main.py`). Lines 805+ are the Groq-based streaming version (used by tests and the ASGI export). The first `if __name__ == "__main__"` block at line 797 blocks, so the second version's entry point at line 1139 never executes when running directly.
- **No `python` alias** — use `python3` explicitly (system has Python 3.12).
- **`requirements.txt` is empty** (Vercel stub only). Use `requirements-full.txt` for all dependencies.
- **No linter is configured** in the repo (no flake8/ruff/mypy config). Lint checks are not part of the project's CI.
- **`GROQ_API_KEY`** is required for the Groq-based LLM path (second version). Without it, the app gracefully degrades with placeholder output.
- **Ollama** is optional — the first version tries to call `localhost:11434`. Without Ollama running, it falls back to placeholder fusion output.
- **`GITHUB_TOKEN`** is optional — enables GitHub repo excavation for dormant repos. Without it, only local folder scanning works in the first version; the second version's `gh` client is `None`.
