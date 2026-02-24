# ⚡ FUSION FURY FORGE 🐼💀💎

**Neon Panda Necromancer** — Excavate dormant GitHub repos, fuse forgotten code into explosive AI components, and dominate the 2026 AI/DeSci stack.

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![Gradio 6](https://img.shields.io/badge/gradio-6.x-orange)](https://gradio.app/)
[![LangGraph](https://img.shields.io/badge/langgraph-1.x-purple)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/groq-llama--3.3--70b-cyan)](https://console.groq.com/)
[![Vercel](https://img.shields.io/badge/deploy-vercel-black)](https://vercel.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## 🔥 What It Does

Fusion Fury Forge is an agentic AI tool that:

1. **Excavates** — scans a local directory or clones a dormant GitHub repo (inactive > 1 year) and extracts Python snippets
2. **Fuses** — sends the snippets + your goal to a Groq LLM (streamed live), asking it to resurrect them into a single advanced AI component
3. **Delivers** — outputs the fused code, a hip-hop war report, a gore-neon art prompt, and a mixtape narration drop

The Gradio UI streams the generated code **token by token** with live status indicators at each step.

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/kwizzlesurp10-ctrl/fusion-fury-forge
cd fusion-fury-forge
pip install -r requirements-full.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env — set GROQ_API_KEY (required) and GITHUB_TOKEN (optional)
```

Get a free Groq API key at [console.groq.com](https://console.groq.com/).

### 3. Run

```bash
python main.py
# → Opens at http://localhost:7860
```

---

## 🎯 Usage

### Input Types

| Input | Example | What happens |
|---|---|---|
| **Free-text goal** | `Build a RAG voice agent` | LLM fuses from scratch with no snippets |
| **Local path** | `/path/to/old/project` | Scans `.py` files, fuses top 5 |
| **GitHub URL** | `https://github.com/user/dead-repo` | Clones if dormant (>1 yr), scans, fuses |

### Model Selector

Pick from 5 Groq-hosted models in the **🤖 Model** dropdown (same row as the goal input):
- `llama-3.3-70b-versatile` (default — best quality)
- `llama3-70b-8192`
- `llama3-8b-8192` (fastest)
- `mixtral-8x7b-32768`
- `gemma2-9b-it`

### Outputs

| Field | Description |
|---|---|
| **Status** | Live step indicator: Excavating → Fusing → Done |
| **Fused Lethal Code** | Streams live as the LLM generates it |
| **Panda War Report** | Hip-hop bars describing the resurrection |
| **Album Art Prompt** | Gore-neon visual prompt for image generation |
| **Mixtape Narration** | Victory drop text |

---

## 🏗️ Architecture

```
main.py
├── excavate_dormant()      — local dir scan or GitHub clone
├── _call_llm()             — blocking Groq call (used by LangGraph)
├── _call_llm_stream()      — streaming Groq generator (used by Gradio)
├── _build_fusion_prompt()  — prompt engineering helper
├── _parse_llm_output()     — code block + bars extractor
├── fuse_snippets()         — LangGraph node
├── forge_app               — compiled LangGraph StateGraph
└── gradio_interface()      — streaming generator → Gradio UI
```

**LangGraph workflow** (used for the non-streaming / API path):
```
excavate → fuse → END
```

**Gradio UI** uses a streaming Python generator so the fused code appears live.

---

## ☁️ Deploy to Vercel

```bash
npm i -g vercel
vercel
```

Set environment variables in the Vercel dashboard:
- `GROQ_API_KEY` — required
- `GITHUB_TOKEN` — optional (enables GitHub repo excavation)
- `GROQ_MODEL` — optional (defaults to `llama-3.3-70b-versatile`)

The `vercel.json` routes all traffic to `api/index.py`, which exports the Gradio ASGI app.

---

## 🧪 Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

29 tests covering excavation, LLM streaming, prompt building, output parsing, Gradio interface, and ASGI export — all run without live API keys.

---

## 🔧 Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | ✅ Yes | — | Groq API key for LLM calls |
| `GITHUB_TOKEN` | No | — | GitHub PAT for repo excavation |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Model for fusion |
| `PORT` | No | `7860` | Local server port |
| `TEMP_CLONE_DIR` | No | `/tmp/fusion_fury_clone` | Clone directory for dormant repos |

---

## 📁 Project Structure

```
fusion-fury-forge/
├── main.py              # Core app — Gradio UI + LangGraph workflow
├── api/
│   └── index.py         # Vercel ASGI entry point
├── tests/
│   └── test_main.py     # 29 unit tests
├── requirements.txt     # Python dependencies
├── vercel.json          # Vercel deployment config
├── .env.example         # Environment variable template
└── README.md
```

---

## 📜 License

MIT — see [LICENSE](LICENSE).

