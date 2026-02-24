"""
Tests for Fusion Fury Forge — main.py
Mocks LLM and GitHub so tests pass without API keys.
"""
import os
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_DORMANT_DAYS_TEST = 400   # well above the 365-day dormancy threshold
_ACTIVE_DAYS_TEST = 10    # well below the 365-day dormancy threshold

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_groq_response(content: str):
    """Build a mock Groq ChatCompletion response."""
    choice = SimpleNamespace(message=SimpleNamespace(content=content))
    return SimpleNamespace(choices=[choice])


def _consume_generator(gen):
    """Consume a generator and return the final yielded value."""
    last = None
    for value in gen:
        last = value
    return last


# ---------------------------------------------------------------------------
# excavate_dormant
# ---------------------------------------------------------------------------

class TestExcavateDormant:
    def test_nonexistent_path_returns_empty(self):
        from main import excavate_dormant
        assert excavate_dormant("/tmp/this_does_not_exist_xyz") == []

    def test_local_dir_scans_py_files(self, tmp_path):
        from main import excavate_dormant
        (tmp_path / "a.py").write_text("print('hello')")
        (tmp_path / "b.py").write_text("x = 42")
        (tmp_path / "skip.txt").write_text("not python")
        snippets = excavate_dormant(str(tmp_path))
        assert len(snippets) == 2
        contents = "\n".join(snippets)
        assert "print('hello')" in contents
        assert "x = 42" in contents

    def test_local_dir_limits_to_five(self, tmp_path):
        from main import excavate_dormant
        for i in range(10):
            (tmp_path / f"f{i}.py").write_text(f"# file {i}")
        snippets = excavate_dormant(str(tmp_path))
        assert len(snippets) <= 5

    def test_no_github_client_skips_url(self):
        from main import excavate_dormant
        with patch("main.gh", None):
            result = excavate_dormant("https://github.com/someone/repo")
        assert result == []

    def test_dormant_repo_cloned_and_scanned(self, tmp_path):
        """Active GitHub repo (dormant >365 days) triggers clone + local scan."""
        from main import excavate_dormant

        old_date = datetime.now(timezone.utc) - timedelta(days=_DORMANT_DAYS_TEST)
        mock_repo = MagicMock()
        mock_repo.pushed_at = old_date

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        clone_dir = str(tmp_path / "cloned")
        os.makedirs(clone_dir, exist_ok=True)
        (tmp_path / "cloned" / "code.py").write_text("# dormant gold")

        with (
            patch("main.gh", mock_gh),
            patch("main.TEMP_CLONE_DIR", clone_dir),
            patch("main.git.Repo.clone_from"),  # prevent real git call
            patch("main.shutil.rmtree"),  # prevent deleting our pre-built dir
        ):
            snippets = excavate_dormant("https://github.com/old/repo")

        assert any("dormant gold" in s for s in snippets)

    def test_non_dormant_repo_skipped(self):
        """Repo pushed recently should NOT be cloned."""
        from main import excavate_dormant

        recent_date = datetime.now(timezone.utc) - timedelta(days=_ACTIVE_DAYS_TEST)
        mock_repo = MagicMock()
        mock_repo.pushed_at = recent_date

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with (
            patch("main.gh", mock_gh),
            patch("main.git.Repo.clone_from") as mock_clone,
        ):
            result = excavate_dormant("https://github.com/active/repo")

        mock_clone.assert_not_called()
        assert result == []

    def test_github_exception_returns_empty(self):
        """GitHub API errors should be swallowed, returning []."""
        from main import excavate_dormant

        mock_gh = MagicMock()
        mock_gh.get_repo.side_effect = Exception("rate limited")

        with patch("main.gh", mock_gh):
            result = excavate_dormant("https://github.com/someone/repo")

        assert result == []


# ---------------------------------------------------------------------------
# _call_llm
# ---------------------------------------------------------------------------

class TestCallLlm:
    def test_no_client_returns_placeholder(self):
        from main import _call_llm
        with patch("main.groq_client", None):
            result = _call_llm("hello")
        assert "GROQ_API_KEY" in result

    def test_with_client_returns_content(self):
        from main import _call_llm
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_groq_response("panda says hi")
        with patch("main.groq_client", mock_client):
            result = _call_llm("hello")
        assert result == "panda says hi"


# ---------------------------------------------------------------------------
# _call_llm_stream
# ---------------------------------------------------------------------------

class TestCallLlmStream:
    def test_no_client_yields_placeholder(self):
        from main import _call_llm_stream
        with patch("main.groq_client", None):
            result = list(_call_llm_stream("hello"))
        assert any("GROQ_API_KEY" in chunk for chunk in result)

    def test_streams_chunks(self):
        from main import _call_llm_stream

        # Simulate a Groq streaming response context manager
        chunk1 = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hello "))])
        chunk2 = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))])
        stream_ctx = MagicMock()
        stream_ctx.__enter__ = MagicMock(return_value=iter([chunk1, chunk2]))
        stream_ctx.__exit__ = MagicMock(return_value=False)

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = stream_ctx

        with patch("main.groq_client", mock_client):
            result = list(_call_llm_stream("hello"))

        assert "hello " in result
        assert "world" in result

    def test_empty_delta_skipped(self):
        from main import _call_llm_stream

        chunk_empty = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=""))])
        chunk_real = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="code"))])
        stream_ctx = MagicMock()
        stream_ctx.__enter__ = MagicMock(return_value=iter([chunk_empty, chunk_real]))
        stream_ctx.__exit__ = MagicMock(return_value=False)

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = stream_ctx

        with patch("main.groq_client", mock_client):
            result = list(_call_llm_stream("hello"))

        assert "" not in result
        assert "code" in result


# ---------------------------------------------------------------------------
# _build_fusion_prompt
# ---------------------------------------------------------------------------

class TestBuildFusionPrompt:
    def test_includes_goal(self):
        from main import _build_fusion_prompt
        prompt = _build_fusion_prompt("build a RAG agent", [])
        assert "build a RAG agent" in prompt

    def test_includes_snippets(self):
        from main import _build_fusion_prompt
        prompt = _build_fusion_prompt("goal", ["def foo(): pass", "x = 1"])
        assert "def foo(): pass" in prompt

    def test_no_snippets_placeholder(self):
        from main import _build_fusion_prompt
        prompt = _build_fusion_prompt("goal", [])
        assert "(no snippets found)" in prompt


# ---------------------------------------------------------------------------
# _parse_llm_output
# ---------------------------------------------------------------------------

class TestParseLlmOutput:
    def test_extracts_code_and_bars(self):
        from main import _parse_llm_output
        raw = "```python\ndef fused(): return 42\n```\nPanda claws rip graves"
        code, bars = _parse_llm_output(raw)
        assert "def fused(): return 42" in code
        assert "Panda claws" in bars

    def test_no_code_block_returns_fallback(self):
        from main import _parse_llm_output
        code, _ = _parse_llm_output("no code block here")
        assert "# Fusion incomplete" in code

    def test_empty_bars_returns_default(self):
        from main import _parse_llm_output
        _, bars = _parse_llm_output("```python\npass\n```")
        assert bars  # should have a fallback placeholder


# ---------------------------------------------------------------------------
# fuse_snippets
# ---------------------------------------------------------------------------

class TestFuseSnippets:
    def _make_state(self, snippets=None):
        return {
            "goal": "build a RAG agent",
            "code_snippets": snippets or ["def foo(): pass"],
            "fused_code": "",
            "report": "",
        }

    def test_extracts_python_code_block(self):
        from main import fuse_snippets
        llm_output = textwrap.dedent("""\
            Here's your fusion:
            ```python
            def fused(): return 42
            ```
            Panda claws rip code from graves...
        """)
        with patch("main._call_llm", return_value=llm_output):
            result = fuse_snippets(self._make_state())
        assert "def fused(): return 42" in result["fused_code"]

    def test_no_code_block_returns_fallback(self):
        from main import fuse_snippets
        with patch("main._call_llm", return_value="no code block here"):
            result = fuse_snippets(self._make_state())
        assert "# Fusion incomplete" in result["fused_code"]

    def test_report_contains_dominate(self):
        from main import fuse_snippets
        with patch("main._call_llm", return_value="```python\npass\n```\nbars go here"):
            result = fuse_snippets(self._make_state())
        assert "dominate" in result["report"]

    def test_empty_snippets_handled(self):
        from main import fuse_snippets
        with patch("main._call_llm", return_value="```python\npass\n```"):
            result = fuse_snippets(self._make_state(snippets=[]))
        assert "fused_code" in result


# ---------------------------------------------------------------------------
# gradio_interface (streaming generator — end-to-end via mocked LLM)
# ---------------------------------------------------------------------------

class TestGradioInterface:
    def test_empty_goal_returns_placeholder(self):
        from main import gradio_interface
        code, report, art, mix, status = _consume_generator(gradio_interface(""))
        assert "Provide a goal" in code

    def test_blank_goal_returns_placeholder(self):
        from main import gradio_interface
        code, report, art, mix, status = _consume_generator(gradio_interface("   "))
        assert "Provide a goal" in code

    def test_valid_goal_yields_multiple_times(self, tmp_path):
        from main import gradio_interface
        (tmp_path / "old.py").write_text("def ancient(): pass")
        llm_tokens = ["```python\n", "def resurrected(): return 99\n", "```\n", "Panda war bars"]

        def fake_stream(prompt, model=None):
            yield from llm_tokens

        with patch("main._call_llm_stream", side_effect=fake_stream):
            results = list(gradio_interface(str(tmp_path)))

        # Should yield status steps + final
        assert len(results) >= 3

    def test_valid_goal_final_output(self, tmp_path):
        from main import gradio_interface
        (tmp_path / "old.py").write_text("def ancient(): pass")
        llm_tokens = ["```python\n", "def resurrected(): return 99\n", "```\n", "Panda war bars"]

        def fake_stream(prompt, model=None):
            yield from llm_tokens

        with patch("main._call_llm_stream", side_effect=fake_stream):
            code, report, art, mix, status = _consume_generator(gradio_interface(str(tmp_path)))

        assert "resurrected" in code
        assert "dominate" in report
        assert "panda" in art.lower()
        assert "🐼" in mix
        assert "Done" in status

    def test_github_url_goal(self):
        from main import gradio_interface
        llm_tokens = ["```python\npass\n```"]

        def fake_stream(prompt, model=None):
            yield from llm_tokens

        with (
            patch("main.gh", None),
            patch("main._call_llm_stream", side_effect=fake_stream),
        ):
            result = _consume_generator(gradio_interface("https://github.com/someone/dead-repo"))
        assert len(result) == 5

    def test_status_shows_excavating_then_done(self, tmp_path):
        from main import gradio_interface
        (tmp_path / "x.py").write_text("pass")

        def fake_stream(prompt, model=None):
            yield "```python\npass\n```"

        with patch("main._call_llm_stream", side_effect=fake_stream):
            statuses = [r[4] for r in gradio_interface(str(tmp_path))]

        assert any("Excavating" in s for s in statuses)
        assert any("Done" in s for s in statuses)


# ---------------------------------------------------------------------------
# Vercel ASGI app export
# ---------------------------------------------------------------------------

class TestAsgiApp:
    def test_app_is_exported(self):
        import main
        assert hasattr(main, "app")
        assert callable(main.app)

