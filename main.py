"""
Fusion Fury Forge — Dormant-Code Resurrection Chamber
Excavates dormant repos/local folders, fuses old snippets into advanced AI
components via a LangGraph agentic workflow, and drops a hip-hop war report
with ElevenLabs (or local) TTS.

Stack: Python 3.11+, GitPython, PyGithub, LangGraph, Ollama/Llama3.2, Gradio
"""

from __future__ import annotations

import os
import io
import re
import glob
import base64
import datetime
import textwrap
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Optional heavy imports — degrade gracefully so the UI always starts
# ---------------------------------------------------------------------------
try:
    import git  # gitpython
    _HAS_GIT = True
except ImportError:
    _HAS_GIT = False

try:
    from github import Github, GithubException  # PyGithub
    _HAS_GITHUB = True
except ImportError:
    _HAS_GITHUB = False

try:
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage, SystemMessage
    _HAS_OLLAMA = True
except ImportError:
    _HAS_OLLAMA = False

try:
    from langgraph.graph import StateGraph, END
    _HAS_LANGGRAPH = True
except ImportError:
    _HAS_LANGGRAPH = False

try:
    from elevenlabs import ElevenLabs
    _HAS_ELEVENLABS = True
except ImportError:
    _HAS_ELEVENLABS = False

import gradio as gr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
ELEVENLABS_API_KEY: str = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID: str = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")

# Dormancy thresholds
DORMANT_STARS_MAX: int = 50
DORMANT_MONTHS: int = 12

# Code file extensions to harvest
CODE_EXTENSIONS: set[str] = {
    ".py", ".js", ".ts", ".java", ".go", ".rb", ".rs", ".cpp", ".c", ".cs",
    ".swift", ".kt", ".scala", ".php", ".r", ".sh", ".sql", ".html", ".css",
}

# ---------------------------------------------------------------------------
# FusionState — the shared state dict that flows through LangGraph nodes
# ---------------------------------------------------------------------------
class FusionState(TypedDict):
    """State that travels through the Fusion Fury Forge agentic workflow."""

    # Inputs
    source: str                    # "github" | "local"
    github_query: str              # GitHub search query (when source == "github")
    local_path: str                # Local folder path (when source == "local")
    local_include_all_files: bool  # When local: include all files (ignore 12‑month dormant filter)
    fusion_goal: str               # What the user wants to build / achieve

    # Excavation outputs
    dormant_repos: list[dict[str, Any]]    # List of dormant repo metadata dicts
    snippets: list[dict[str, str]]         # {"filename": ..., "code": ..., "repo": ...}

    # Fusion outputs
    fused_component: str           # The generated advanced AI component code
    war_report: str                # Hip-hop war report text
    audio_path: str                # Path to the TTS audio file (may be empty)

    # Status / logging
    log: Annotated[list[str], lambda a, b: a + b]  # Append-only log lines


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _log(state: FusionState, msg: str) -> dict:
    """Return a partial state update that appends a log line."""
    return {"log": [msg]}


def _is_dormant(last_push_dt: datetime.datetime) -> bool:
    """Return True if last_push_dt is older than DORMANT_MONTHS."""
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        days=DORMANT_MONTHS * 30
    )
    if last_push_dt.tzinfo is None:
        last_push_dt = last_push_dt.replace(tzinfo=datetime.timezone.utc)
    return last_push_dt < cutoff


def _truncate(text: str, max_chars: int = 2000) -> str:
    return text[:max_chars] + "…" if len(text) > max_chars else text


# ---------------------------------------------------------------------------
# Excavation: GitHub public repos
# ---------------------------------------------------------------------------

def _excavate_github(query: str, max_repos: int = 5) -> tuple[list[dict], list[dict]]:
    """
    Search GitHub for dormant repos matching *query*.

    Returns (repo_metadata_list, snippet_list).
    """
    if not _HAS_GITHUB:
        return [], []

    gh = Github(GITHUB_TOKEN or None)
    repos_meta: list[dict] = []
    snippets: list[dict] = []

    try:
        results = gh.search_repositories(
            query=f"{query} stars:<{DORMANT_STARS_MAX}",
            sort="updated",
            order="asc",
        )
        count = 0
        for repo in results:
            if count >= max_repos:
                break
            pushed = repo.pushed_at
            if pushed is None or not _is_dormant(pushed):
                continue

            meta = {
                "name": repo.full_name,
                "stars": repo.stargazers_count,
                "last_push": pushed.isoformat(),
                "description": repo.description or "",
                "url": repo.html_url,
                "language": repo.language or "unknown",
            }
            repos_meta.append(meta)

            # Harvest up to 3 code files from the repo
            try:
                contents = repo.get_contents("")
                harvested = 0
                while contents and harvested < 3:
                    item = contents.pop(0)
                    if item.type == "dir":
                        contents.extend(repo.get_contents(item.path))
                    elif (
                        item.type == "file"
                        and Path(item.name).suffix in CODE_EXTENSIONS
                        and item.size < 50_000
                    ):
                        try:
                            raw = base64.b64decode(item.content).decode(
                                "utf-8", errors="replace"
                            )
                            snippets.append(
                                {
                                    "filename": item.name,
                                    "code": _truncate(raw),
                                    "repo": repo.full_name,
                                }
                            )
                            harvested += 1
                        except Exception:
                            pass
            except GithubException:
                pass

            count += 1
    except Exception:
        pass

    return repos_meta, snippets


# ---------------------------------------------------------------------------
# Excavation: local folder
# ---------------------------------------------------------------------------

def _excavate_local(
    folder: str, max_files: int = 10, include_all_files: bool = False
) -> tuple[list[dict], list[dict]]:
    """
    Walk a local folder and return code snippets.
    By default only files not modified in DORMANT_MONTHS are included; set include_all_files=True to harvest all.
    """
    repos_meta: list[dict] = []
    snippets: list[dict] = []

    cutoff = datetime.datetime.now() - datetime.timedelta(days=DORMANT_MONTHS * 30)
    folder_path = Path(folder).expanduser().resolve()

    if not folder_path.is_dir():
        return repos_meta, snippets

    if _HAS_GIT:
        try:
            grepo = git.Repo(str(folder_path), search_parent_directories=True)
            last_commit_dt = datetime.datetime.fromtimestamp(
                grepo.head.commit.committed_date
            )
            repos_meta.append(
                {
                    "name": folder_path.name,
                    "stars": 0,
                    "last_push": last_commit_dt.isoformat(),
                    "description": f"Local git repo at {folder_path}",
                    "url": str(folder_path),
                    "language": "mixed",
                }
            )
        except Exception:
            repos_meta.append(
                {
                    "name": folder_path.name,
                    "stars": 0,
                    "last_push": "unknown",
                    "description": f"Local folder at {folder_path}",
                    "url": str(folder_path),
                    "language": "mixed",
                }
            )

    collected = 0
    for ext in CODE_EXTENSIONS:
        for filepath in folder_path.rglob(f"*{ext}"):
            if collected >= max_files:
                break
            try:
                if include_all_files:
                    include = True
                else:
                    mtime = datetime.datetime.fromtimestamp(filepath.stat().st_mtime)
                    include = mtime < cutoff
                if include:
                    raw = filepath.read_text(errors="replace")
                    snippets.append(
                        {
                            "filename": filepath.name,
                            "code": _truncate(raw),
                            "repo": str(folder_path.name),
                        }
                    )
                    collected += 1
            except Exception:
                pass
        if collected >= max_files:
            break

    return repos_meta, snippets


# ---------------------------------------------------------------------------
# LangGraph nodes
# ---------------------------------------------------------------------------

def excavate_dormant(state: FusionState) -> dict:
    """
    LangGraph node — Excavate dormant repos or local folders.

    Updates state with dormant_repos and snippets.
    """
    source = state.get("source", "github")
    updates: dict = {"dormant_repos": [], "snippets": [], "log": []}

    if source == "github":
        query = state.get("github_query", "python machine learning")
        updates["log"].append(f"🔍 Excavating GitHub: query='{query}'")
        repos, snippets = _excavate_github(query)
    else:
        folder = state.get("local_path", ".")
        include_all = state.get("local_include_all_files", False)
        updates["log"].append(
            f"🔍 Excavating local folder: {folder}"
            + (" (all files)" if include_all else " (dormant only)")
        )
        repos, snippets = _excavate_local(folder, include_all_files=include_all)

    updates["dormant_repos"] = repos
    updates["snippets"] = snippets
    updates["log"].append(
        f"⚡ Excavated {len(repos)} dormant repo(s), {len(snippets)} snippet(s)."
    )
    return updates


def fuse_snippets(state: FusionState) -> dict:
    """
    LangGraph node — Fuse code snippets into an advanced AI component via Ollama.
    """
    snippets = state.get("snippets", [])
    goal = state.get("fusion_goal", "Build an advanced AI component")
    updates: dict = {"fused_component": "", "log": []}

    if not snippets:
        updates["fused_component"] = "# No snippets available to fuse."
        updates["log"].append("⚠️  No snippets to fuse — skipping LLM call.")
        return updates

    if not _HAS_OLLAMA or not _HAS_LANGGRAPH:
        updates["fused_component"] = (
            "# [Ollama / LangGraph not installed — returning placeholder]\n"
            "# Install requirements: pip install -r requirements.txt\n"
            "# and ensure Ollama is running with the configured model.\n\n"
            + "\n\n".join(
                f"# --- {s['repo']}/{s['filename']} ---\n{s['code']}"
                for s in snippets[:3]
            )
        )
        updates["log"].append("⚠️  Ollama/LangGraph unavailable — using placeholder fusion.")
        return updates

    # Build a prompt from the snippets
    snippet_block = "\n\n".join(
        f"### {s['repo']}/{s['filename']}\n```\n{s['code']}\n```" for s in snippets[:5]
    )
    system_prompt = textwrap.dedent(
        """
        You are the Fusion Fury Forge — a neon-coded necromancer that resurrects dormant code.
        Given old code snippets, synthesize them into a single, modern, advanced AI component
        that combines their best ideas. Output ONLY clean, well-commented Python code.
        """
    ).strip()
    human_prompt = textwrap.dedent(
        f"""
        FUSION GOAL: {goal}

        DORMANT SNIPPETS:
        {snippet_block}

        Fuse these into one advanced, production-ready Python AI component.
        Include a module docstring, type hints, and at least one example usage block.
        """
    ).strip()

    try:
        updates["log"].append(f"🤖 Calling Ollama model '{OLLAMA_MODEL}' for fusion…")
        llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.7)
        response = llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
        )
        updates["fused_component"] = response.content
        updates["log"].append("✅ Fusion complete.")
    except Exception as exc:
        updates["fused_component"] = f"# Fusion failed: {exc}\n"
        updates["log"].append(f"❌ Fusion error: {exc}")

    return updates


def generate_war_report(state: FusionState) -> dict:
    """
    LangGraph node — Generate a hip-hop war report describing the fusion run.
    """
    repos = state.get("dormant_repos", [])
    snippets = state.get("snippets", [])
    goal = state.get("fusion_goal", "dominate the stack")
    fused = state.get("fused_component", "")
    updates: dict = {"war_report": "", "audio_path": "", "log": []}

    repo_names = ", ".join(r["name"] for r in repos[:3]) or "the void"
    snippet_count = len(snippets)

    def _fallback_war_report() -> str:
        return textwrap.dedent(
            f"""
            🎤 WAR REPORT — FUSION FURY FORGE 🔥

            Yo, listen up — we dug through the digital graveyard,
            pulled {snippet_count} dead snippets from {repo_names}.
            The goal was clear: {goal}.
            We flipped the script, fused the code, and now it's reborn—
            advanced AI component locked, loaded, and ready to perform.

            VICTORY. The forge never sleeps. 🏆
            """
        ).strip()

    if not _HAS_OLLAMA:
        report = _fallback_war_report()
    else:
        prompt = textwrap.dedent(
            f"""
            Write a short, hype hip-hop war report (8–12 lines, rap style, with emojis)
            about a coding session where dormant repos ({repo_names}) were excavated
            ({snippet_count} snippets harvested) and fused into: {goal}.
            Make it sound like a battle victory announcement from a neon cyber-rapper.
            """
        ).strip()
        try:
            llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.9)
            response = llm.invoke([HumanMessage(content=prompt)])
            report = response.content
        except Exception:
            report = _fallback_war_report()

    updates["war_report"] = report
    updates["log"].append("🎤 War report generated.")

    # TTS narration
    audio_path = _narrate(report)
    updates["audio_path"] = audio_path
    if audio_path:
        updates["log"].append(f"🔊 TTS audio saved: {audio_path}")
    else:
        updates["log"].append("🔇 TTS narration skipped (no API key / library).")

    return updates


def _narrate(text: str) -> str:
    """
    Narrate *text* via ElevenLabs TTS or return '' if unavailable.
    Returns path to saved audio file.
    """
    if not _HAS_ELEVENLABS or not ELEVENLABS_API_KEY:
        return ""

    try:
        client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
        audio_bytes = client.generate(
            text=text,
            voice=ELEVENLABS_VOICE_ID,
            model="eleven_monolingual_v1",
        )
        # Consume generator if needed
        if not isinstance(audio_bytes, (bytes, bytearray)):
            audio_bytes = b"".join(audio_bytes)

        out_path = "/tmp/fusion_war_report.mp3"
        with open(out_path, "wb") as f:
            f.write(audio_bytes)
        return out_path
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Build the LangGraph workflow
# ---------------------------------------------------------------------------

def build_workflow():
    """Compile and return the LangGraph StateGraph for the fusion pipeline."""
    if not _HAS_LANGGRAPH:
        return None

    graph = StateGraph(FusionState)
    graph.add_node("excavate", excavate_dormant)
    graph.add_node("fuse", fuse_snippets)
    graph.add_node("report", generate_war_report)

    graph.set_entry_point("excavate")
    graph.add_edge("excavate", "fuse")
    graph.add_edge("fuse", "report")
    graph.add_edge("report", END)

    return graph.compile()


WORKFLOW = build_workflow()


# ---------------------------------------------------------------------------
# High-level runner (called from the Gradio UI)
# ---------------------------------------------------------------------------

def run_fusion(
    source: str,
    github_query: str,
    local_path: str,
    local_include_all_files: bool,
    fusion_goal: str,
) -> tuple[str, str, str, str | None]:
    """
    Run the full Fusion Fury Forge pipeline.

    Returns (fused_component, war_report, log_text, audio_path_or_None).
    """
    local_path_normalized = (local_path or ".").strip() or "."
    initial_state: FusionState = {
        "source": source.lower(),
        "github_query": github_query,
        "local_path": local_path_normalized,
        "local_include_all_files": local_include_all_files,
        "fusion_goal": fusion_goal,
        "dormant_repos": [],
        "snippets": [],
        "fused_component": "",
        "war_report": "",
        "audio_path": "",
        "log": [],
    }

    if WORKFLOW is not None:
        final_state = WORKFLOW.invoke(initial_state)
    else:
        # Manual fallback if LangGraph is missing
        s = dict(initial_state)
        s.update(excavate_dormant(s))
        s.update(fuse_snippets(s))
        s.update(generate_war_report(s))
        final_state = s

    log_text = "\n".join(final_state.get("log", []))
    audio = final_state.get("audio_path") or None
    return (
        final_state.get("fused_component", ""),
        final_state.get("war_report", ""),
        log_text,
        audio,
    )


# ---------------------------------------------------------------------------
# Cyberpunk Gradio UI
# ---------------------------------------------------------------------------

NEON_CSS = """
/* ── Fusion Fury Forge — Neon Cyberpunk Theme ── */
:root {
    --neon-purple: #bf00ff;
    --neon-pink:   #ff007f;
    --neon-cyan:   #00e5ff;
    --neon-green:  #39ff14;
    --dark-bg:     #0a0010;
    --panel-bg:    #110020;
    --border-glow: 0 0 8px var(--neon-purple), 0 0 20px var(--neon-pink);
}

body, .gradio-container {
    background-color: var(--dark-bg) !important;
    color: #e0d0ff !important;
    font-family: 'Courier New', Courier, monospace !important;
}

h1, h2, h3 {
    color: var(--neon-pink) !important;
    text-shadow: 0 0 10px var(--neon-pink), 0 0 30px var(--neon-purple);
    letter-spacing: 2px;
}

/* glitch animation on the main title */
@keyframes glitch {
    0%   { text-shadow: 2px 0 var(--neon-cyan), -2px 0 var(--neon-pink); }
    20%  { text-shadow: -2px 0 var(--neon-cyan),  2px 0 var(--neon-pink); }
    40%  { text-shadow: 2px 0 var(--neon-purple), -2px 0 var(--neon-cyan); }
    60%  { text-shadow: 0 2px var(--neon-pink),    0 -2px var(--neon-cyan); }
    80%  { text-shadow: -2px 0 var(--neon-purple),  2px 0 var(--neon-green); }
    100% { text-shadow: 2px 0 var(--neon-cyan), -2px 0 var(--neon-pink); }
}

.glitch-title {
    animation: glitch 2s infinite;
    font-size: 2rem;
    font-weight: 900;
}

/* Input & textarea borders */
textarea, input[type="text"] {
    background-color: var(--panel-bg) !important;
    border: 1px solid var(--neon-purple) !important;
    color: #e0d0ff !important;
    box-shadow: var(--border-glow) !important;
}

/* Buttons */
button.primary {
    background: linear-gradient(135deg, var(--neon-purple), var(--neon-pink)) !important;
    border: none !important;
    color: #fff !important;
    font-weight: bold !important;
    letter-spacing: 1px !important;
    box-shadow: 0 0 12px var(--neon-purple) !important;
    transition: box-shadow 0.3s ease !important;
}
button.primary:hover {
    box-shadow: 0 0 24px var(--neon-pink), 0 0 40px var(--neon-purple) !important;
}

/* Tab labels */
.tab-nav button {
    color: var(--neon-cyan) !important;
    border-bottom: 2px solid transparent !important;
}
.tab-nav button.selected {
    border-bottom: 2px solid var(--neon-pink) !important;
    color: var(--neon-pink) !important;
}

/* Code output */
.output-code, .code-output {
    background-color: #0d001a !important;
    border: 1px solid var(--neon-cyan) !important;
    box-shadow: 0 0 6px var(--neon-cyan) !important;
    color: var(--neon-green) !important;
}

/* Radio group */
.radio-group label {
    color: var(--neon-cyan) !important;
}

/* Accordion */
.accordion {
    border: 1px solid var(--neon-purple) !important;
}
"""

BANNER_HTML = """
<div style="text-align:center; padding: 20px 0;">
  <h1 class="glitch-title" style="
      color:#ff007f;
      text-shadow: 2px 0 #00e5ff, -2px 0 #bf00ff;
      font-size:2.4rem; font-family:'Courier New',monospace; letter-spacing:4px;">
    ⚡ FUSION FURY FORGE ⚡
  </h1>
  <p style="color:#bf00ff; font-size:1rem; letter-spacing:2px; margin-top:-8px;">
    DORMANT-CODE RESURRECTION CHAMBER
  </p>
  <p style="color:#555; font-size:0.8rem;">
    Excavate · Fuse · Dominate
  </p>
</div>
"""


def build_ui() -> gr.Blocks:
    """Build and return the Gradio Blocks interface."""
    with gr.Blocks(css=NEON_CSS, title="⚡ Fusion Fury Forge") as demo:

        gr.HTML(BANNER_HTML)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 🔍 Excavation Target", elem_classes=["neon-heading"])

                source_radio = gr.Radio(
                    choices=["GitHub", "Local"],
                    value="GitHub",
                    label="Source Type",
                    interactive=True,
                )
                gr.Markdown(
                    "*Local:* type a path or browse (e.g. Grok export folder). Harvests code not modified in 12+ months.",
                    elem_classes=["excavation-hint"],
                )

                github_query = gr.Textbox(
                    label="GitHub Search Query",
                    placeholder="e.g. python neural network",
                    value="python machine learning",
                    visible=True,
                )

                local_path = gr.Textbox(
                    label="Local Folder Path",
                    placeholder="e.g. . or /home/you/Downloads/grok_export",
                    value=".",
                    visible=False,
                )

                local_folder_browser = gr.FileExplorer(
                    root_dir=str(Path.home()),
                    file_count="single",
                    label="Browse to folder",
                    height=220,
                    visible=False,
                )

                local_include_all_files = gr.Checkbox(
                    label="Include all files (ignore 12‑month dormant filter)",
                    value=False,
                    visible=False,
                )

                fusion_goal = gr.Textbox(
                    label="⚔️ Fusion Goal",
                    placeholder="e.g. Build a self-optimising neural pipeline",
                    lines=2,
                    value="Build an advanced AI data-processing pipeline",
                )

                run_btn = gr.Button("🔥 IGNITE FUSION 🔥", variant="primary")

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("🧬 Fused Component"):
                        fused_output = gr.Code(
                            label="Resurrected AI Component",
                            language="python",
                            interactive=False,
                            lines=30,
                        )

                    with gr.Tab("🎤 War Report"):
                        war_output = gr.Textbox(
                            label="Hip-Hop War Report",
                            lines=15,
                            interactive=False,
                        )
                        audio_output = gr.Audio(
                            label="🔊 Narration",
                            visible=True,
                            interactive=False,
                        )

                    with gr.Tab("📡 Mission Log"):
                        log_output = gr.Textbox(
                            label="Forge Log",
                            lines=15,
                            interactive=False,
                        )

        def _toggle_source(choice: str):
            return (
                gr.update(visible=(choice == "GitHub")),
                gr.update(visible=(choice == "Local")),
                gr.update(visible=(choice == "Local")),
                gr.update(visible=(choice == "Local")),
            )

        source_radio.change(
            fn=_toggle_source,
            inputs=[source_radio],
            outputs=[github_query, local_path, local_folder_browser, local_include_all_files],
        )

        def _on_browse_select(sel: str | list[str] | None) -> str:
            if sel is None:
                return "."
            path_str = sel[0] if isinstance(sel, list) and sel else (sel if isinstance(sel, str) else ".")
            if not path_str:
                return "."
            p = Path(path_str)
            if not p.is_absolute():
                p = Path.home() / p
            p = p.resolve()
            return str(p.parent) if p.is_file() else str(p)

        local_folder_browser.change(
            fn=_on_browse_select,
            inputs=[local_folder_browser],
            outputs=[local_path],
        )

        run_btn.click(
            fn=run_fusion,
            inputs=[source_radio, github_query, local_path, local_include_all_files, fusion_goal],
            outputs=[fused_output, war_output, log_output, audio_output],
        )

        gr.Markdown(
            "<div style='text-align:center; color:#333; margin-top:20px; font-size:0.75rem;'>"
            "Fusion Fury Forge · Python 3.11+ · LangGraph · Ollama · Gradio"
            "</div>"
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
# main.py - Fusion Fury Forge
# Neon Panda Necromancer — Resurrect & Fuse Dormant Code
import os
import shutil
from datetime import datetime, timezone
from typing import Generator, Iterator, List, TypedDict
from urllib.parse import urlparse

import git
import gradio as gr
from dotenv import load_dotenv
from github import Auth, Github
from groq import Groq
from langgraph.graph import END, StateGraph

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

gh = Github(auth=Auth.Token(GITHUB_TOKEN)) if GITHUB_TOKEN else None
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# Available Groq models for the UI selector (value must be in this list for Dropdown)
AVAILABLE_MODELS = [
    "llama-3.3-70b-versatile",
    "llama3-70b-8192",
    "llama3-8b-8192",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]
DEFAULT_GROQ_MODEL = AVAILABLE_MODELS[0]

GROQ_MODEL = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
TEMP_CLONE_DIR = os.getenv("TEMP_CLONE_DIR", "/tmp/fusion_fury_clone")


DORMANCY_THRESHOLD_DAYS = 365  # repo is "dormant" if not pushed in over a year
MAX_SNIPPETS = 5               # max snippets to extract from a target (speed cap)
_CODE_BLOCK_PREFIX = "```python"
_CODE_FENCE = "```"


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class FusionState(TypedDict):
    goal: str
    code_snippets: List[str]
    fused_code: str
    report: str


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def excavate_dormant(path_or_repo: str) -> List[str]:
    """Feral dig: scan a local dir or clone a dormant public GitHub repo."""
    snippets: List[str] = []

    if os.path.isdir(path_or_repo):
        # Local folder scan — grab .py files
        for root, _, files in os.walk(path_or_repo):
            for fname in files:
                if fname.endswith(".py"):
                    try:
                        with open(os.path.join(root, fname), "r", errors="replace") as fp:
                            snippets.append(fp.read())
                    except OSError:
                        pass

    elif gh and urlparse(path_or_repo).hostname == "github.com":
        # Clone dormant public repo
        repo_name = path_or_repo.split("github.com/")[-1].rstrip("/")
        try:
            repo = gh.get_repo(repo_name)
            now = datetime.now(timezone.utc)
            pushed_at = repo.pushed_at
            # Ensure timezone-aware comparison
            if pushed_at.tzinfo is None:
                pushed_at = pushed_at.replace(tzinfo=timezone.utc)
            days_dormant = (now - pushed_at).days
            if days_dormant > DORMANCY_THRESHOLD_DAYS:
                clone_dir = TEMP_CLONE_DIR
                if os.path.exists(clone_dir):
                    shutil.rmtree(clone_dir)
                git.Repo.clone_from(path_or_repo, clone_dir)
                snippets = excavate_dormant(clone_dir)
        except Exception:
            pass

    return snippets[:MAX_SNIPPETS]


def _call_llm(prompt: str) -> str:
    """Call the configured LLM and return the full text response."""
    if groq_client is None:
        return (
            "# No LLM configured — set GROQ_API_KEY in your environment.\n"
            "# The panda needs fuel to resurrect code. 🐼\n"
        )
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_completion_tokens=2048,
        top_p=1,
        stream=False,
    )
    return response.choices[0].message.content or ""


def _call_llm_stream(prompt: str, model: str = GROQ_MODEL) -> Iterator[str]:
    """Stream tokens from the LLM one chunk at a time."""
    if groq_client is None:
        yield (
            "# No LLM configured — set GROQ_API_KEY in your environment.\n"
            "# The panda needs fuel to resurrect code. 🐼\n"
        )
        return
    with groq_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_completion_tokens=2048,
        top_p=1,
        stream=True,
        stop=None,
    ) as stream:
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                yield delta


def _build_fusion_prompt(goal: str, snippets: List[str]) -> str:
    """Build the necromancer LLM prompt from goal + snippets."""
    snippet_block = "\n\n".join(snippets) if snippets else "(no snippets found)"
    return f"""
You are a battle-scarred AI code necromancer panda.
Stitch these dormant code fossils into ONE advanced AI component for the goal below.

GOAL: {goal}

SNIPPETS:
{snippet_block}

OUTPUT FORMAT (strictly):
1. A clean, runnable Python code block (```python ... ```) with all required imports.
2. A fusion war report in raw hip-hop bars (8–12 lines) describing what was resurrected.

Keep it lethal. No bloat. No filler. Ship-it-now energy only.
"""


def _parse_llm_output(raw: str) -> tuple[str, str]:
    """Parse (fused_code, bars) from raw LLM output."""
    code_start = raw.find(_CODE_BLOCK_PREFIX)
    if code_start != -1:
        code_end = raw.rfind(_CODE_FENCE, code_start + len(_CODE_FENCE))
        fused = raw[code_start + len(_CODE_BLOCK_PREFIX) : code_end].strip()
    else:
        fused = "# Fusion incomplete — no code block returned. Manual stitch required.\n"

    code_end_idx = raw.rfind(_CODE_FENCE)
    bars = raw[code_end_idx + len(_CODE_FENCE) :].strip() if code_end_idx != -1 else raw.strip()
    if not bars:
        bars = "Panda claws ripped code from graves...\nNeon stitches glow, chains swing in rain..."
    return fused, bars


def fuse_snippets(state: FusionState) -> FusionState:
    """Alchemist core: savage prompt to LLM — stitches dead code into gold."""
    raw = _call_llm(_build_fusion_prompt(state["goal"], state["code_snippets"]))
    fused, bars = _parse_llm_output(raw)
    report = bars + "\n\n🐼💀 Fused component ready to dominate."
    return {"fused_code": fused, "report": report}


# ---------------------------------------------------------------------------
# LangGraph workflow
# ---------------------------------------------------------------------------

def _excavate_node(state: FusionState) -> FusionState:
    return {"code_snippets": excavate_dormant(state["goal"])}


workflow = StateGraph(FusionState)
workflow.add_node("excavate", _excavate_node)
workflow.add_node("fuse", fuse_snippets)
workflow.set_entry_point("excavate")
workflow.add_edge("excavate", "fuse")
workflow.add_edge("fuse", END)
forge_app = workflow.compile()


# ---------------------------------------------------------------------------
# Gradio interface function — streaming generator
# ---------------------------------------------------------------------------

_ART_DESC = (
    "Battle-scarred neon-stitched panda ripping code zombies in electric pink/cyan fog alley — "
    "volumetric rain, glowing sutures, Cuban link chains swinging, diamond grill flashing, "
    "graffiti hoodie drenched in neon overload, motion-blur flow trails, 90s boom-bap thunder."
)
_MIXTAPE = (
    "🎤 Yo! Fusion Fury dropped. Code resurrected from the digital grave. "
    "Streets shook. Chains swinging. Panda necromancer WINS. 🐼🔥💎"
)


def gradio_interface(
    goal: str,
    model: str = GROQ_MODEL,
) -> Generator[tuple[str, str, str, str, str], None, None]:
    """Streaming generator: yields (code, report, art, mixtape, status) tuples."""
    if not goal or not goal.strip():
        yield (
            "# Provide a goal, local path, or GitHub URL to begin.",
            "No goal — no resurrection. Drop your target above. 🐼",
            "",
            "",
            "⚠️ Enter a goal above and hit the button.",
        )
        return

    # Step 1 — excavate
    yield "", "", "", "", "🔍 **Excavating** code fossils from the digital grave..."
    snippets = excavate_dormant(goal.strip())
    count_msg = f"⚗️ Found **{len(snippets)}** snippet(s). Unleashing panda necromancy..."
    yield "", "", "", "", count_msg

    # Step 2 — stream LLM
    prompt = _build_fusion_prompt(goal.strip(), snippets)
    raw_accumulator = ""
    for token in _call_llm_stream(prompt, model=model):
        raw_accumulator += token
        partial_code, _ = _parse_llm_output(raw_accumulator)
        yield partial_code, "", "", "", "🔥 **Fusing** — panda stitching dead code live..."

    # Step 3 — final parse & emit
    fused_code, bars = _parse_llm_output(raw_accumulator)
    report = bars + "\n\n🐼💀 Fused component ready to dominate."
    yield fused_code, report, _ART_DESC, _MIXTAPE, "✅ **Done** — code resurrected. Streets shook."


# ---------------------------------------------------------------------------
# Gradio UI — cyberpunk theme
# ---------------------------------------------------------------------------

_CSS = """
#title { text-align: center; }
#fuse-btn {
    background: linear-gradient(135deg, #8b00ff, #ff007f) !important;
    color: white !important;
    font-weight: bold !important;
    font-size: 1.1em !important;
    border: none !important;
}
#fuse-btn:hover { opacity: 0.85 !important; }
.gradio-container { max-width: 960px; margin: auto; }
"""

with gr.Blocks(title="Fusion Fury Forge 🐼💀💎") as demo:
    gr.Markdown(
        "# ⚡ FUSION FURY FORGE 🐼💀💎\n"
        "**Neon Panda Necromancer** — Excavate dormant repos, fuse forgotten code "
        "into explosive AI components, and dominate the 2026 stack.",
        elem_id="title",
    )

    with gr.Row():
        goal_input = gr.Textbox(
            label="🎯 Goal / Local Path / Dormant Repo URL",
            placeholder=(
                "Build a RAG voice agent  |  /path/to/old/project  |  "
                "https://github.com/olduser/dead-repo"
            ),
            lines=2,
            scale=3,
        )
        model_selector = gr.Dropdown(
            choices=AVAILABLE_MODELS,
            value=GROQ_MODEL if GROQ_MODEL in AVAILABLE_MODELS else DEFAULT_GROQ_MODEL,
            label="🤖 Model",
            scale=1,
        )

    with gr.Row():
        fuse_btn = gr.Button("🔥 UNLEASH THE PANDA NECROMANCY", elem_id="fuse-btn", variant="primary")

    status_out = gr.Markdown(value="", label="Status")

    with gr.Row():
        code_out = gr.Code(
            label="💀 Fused Lethal Code",
            language="python",
            lines=20,
        )

    with gr.Row():
        report_out = gr.Textbox(
            label="🎤 Panda War Report (Hip-Hop Bars)",
            lines=8,
        )

    with gr.Row():
        art_out = gr.Textbox(
            label="🎨 Gore-Neon Album Art Prompt",
            lines=3,
        )
        mix_out = gr.Textbox(
            label="🎵 Mixtape Narration Drop",
            lines=3,
        )

    gr.Markdown(
        "---\n"
        "_Set `GROQ_API_KEY` + optionally `GITHUB_TOKEN` in your `.env` file. "
        "See `.env.example` for details._"
    )

    fuse_btn.click(
        fn=gradio_interface,
        inputs=[goal_input, model_selector],
        outputs=[code_out, report_out, art_out, mix_out, status_out],
        api_name="forge",
    )

# ASGI app — used by Vercel and other ASGI hosts
app = gr.routes.App.create_app(demo)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")), theme=gr.themes.Soft(primary_hue="purple", secondary_hue="pink"), css=_CSS, pwa=True)
