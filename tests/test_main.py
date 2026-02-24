"""
Tests for Fusion Fury Forge — main.py
Mocks LLM and GitHub so tests pass without API keys.
"""
import os
import sys
import tempfile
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
# gradio_interface (end-to-end via mocked LLM)
# ---------------------------------------------------------------------------

class TestGradioInterface:
    def test_empty_goal_returns_placeholder(self):
        from main import gradio_interface
        code, report, art, mix = gradio_interface("")
        assert "Provide a goal" in code

    def test_blank_goal_returns_placeholder(self):
        from main import gradio_interface
        code, report, art, mix = gradio_interface("   ")
        assert "Provide a goal" in code

    def test_valid_goal_returns_four_outputs(self, tmp_path):
        from main import gradio_interface
        # Create a tiny local dir with one .py file
        (tmp_path / "old.py").write_text("def ancient(): pass")
        llm_output = "```python\ndef resurrected(): return 99\n```\nPanda war bars"
        with patch("main._call_llm", return_value=llm_output):
            result = gradio_interface(str(tmp_path))
        assert len(result) == 4
        code, report, art, mix = result
        assert "resurrected" in code
        assert "dominate" in report
        assert "panda" in art.lower()
        assert "🐼" in mix

    def test_github_url_goal(self):
        from main import gradio_interface
        llm_output = "```python\npass\n```\nbars"
        with (
            patch("main.gh", None),  # no GitHub client — safe skip
            patch("main._call_llm", return_value=llm_output),
        ):
            result = gradio_interface("https://github.com/someone/dead-repo")
        assert len(result) == 4


# ---------------------------------------------------------------------------
# Vercel ASGI app export
# ---------------------------------------------------------------------------

class TestAsgiApp:
    def test_app_is_exported(self):
        import main
        assert hasattr(main, "app")
        # Should be a Starlette/FastAPI-compatible ASGI app
        assert callable(main.app)
