# main.py - Fusion Fury Forge
# Neon Panda Necromancer — Resurrect & Fuse Dormant Code
import os
import shutil
from datetime import datetime, timezone
from typing import Generator, Iterator, List, TypedDict
from urllib.parse import urlparse

try:
    import spaces
    if hasattr(spaces, "GPU"):
        @spaces.GPU(duration=1)
        def _spaces_gpu_startup():
            pass
except ImportError:
    spaces = None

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


def _gradio_interface_impl(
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


if spaces is not None and hasattr(spaces, "GPU"):
    gradio_interface = spaces.GPU(duration=120)(_gradio_interface_impl)
else:
    gradio_interface = _gradio_interface_impl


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

# ASGI app for WSGI/ASGI hosts (e.g. gunicorn, uvicorn)
app = gr.routes.App.create_app(demo)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True,
    )
