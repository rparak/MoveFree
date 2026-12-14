"""Tests that no tracked file refers to a file that the release v1.0.0 deleted.

The development notes, the agent files and the media code were deleted from the
tree; they stay in the git history. ``CHANGELOG.md`` may name them, and so may a
permalink at a full commit hash, such as the links of the ADRs to the decision log.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
THIS_FILE = Path(__file__).resolve().relative_to(REPO).as_posix()
ALLOWED_FILES = frozenset({"CHANGELOG.md", ".gitignore", THIS_FILE})
"""Files that may name a deleted file: the changelog tells what was removed, and
``.gitignore`` keeps the private files of coding agents out of the repository."""

DELETED = re.compile(
    r"\b(?:PROGRESS|BACKLOG|DECISIONS|PROJECT|PROJECT_STRUCTURE)\.md\b"
    r"|\bsupport-chat\.md\b"
    r"|(?<![\w.])\.claude/"
    r"|\bmake_support_chat\b"
    r"|\b(?:plot_results|make_readme_assets|render_hero|render_how_it_works|render_methods)\b"
    r"|\bmovefree\.viz\.(?:plots|results|hero|how_it_works|methods_animation|diagram)\b"
    r"|\bviz/(?:plots|results|hero|how_it_works|methods_animation|diagram)\.py\b"
    r"|\bviz/(?:results|readme_assets|hero|how_it_works|methods_animation|diagram)\.yaml\b"
    r"|\bassets\.json\b"
    r"|\.mplstyle\b"
)
"""A name of a deleted document, agent folder, script, module or config."""

PERMALINK = re.compile(
    r"(?:\[[^\]]*\]\()?https://github\.com/rparak/MoveFree/blob/[0-9a-f]{40}/[^)\s\"'>]*\)?"
)
"""A link to a file at a full commit hash, with its Markdown text: it points into the history."""


def tracked() -> list[str]:
    """The files that git tracks, relative to the repository."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607 - git from the PATH, as in CI
        cwd=REPO,
        capture_output=True,
        check=True,
    )
    return [name for name in result.stdout.decode().split("\0") if name]


def references(text: str) -> list[str]:
    """The names of deleted files in a text, outside permalinks at a commit."""
    return [match.group(0) for match in DELETED.finditer(PERMALINK.sub("", text))]


def text_of(name: str) -> str | None:
    """The text of a tracked file, or ``None`` for a binary file."""
    try:
        return (REPO / name).read_text(encoding="utf-8")
    except (UnicodeDecodeError, FileNotFoundError):
        return None


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("see docs/DECISIONS.md", ["DECISIONS.md"]),
        ("the skills in .claude/skills/", [".claude/"]),
        ("python scripts/make_readme_assets.py", ["make_readme_assets"]),
        ("from movefree.viz.plots import plot_style", ["movefree.viz.plots"]),
        ("configs/viz/hero.yaml", ["viz/hero.yaml"]),
        ("docs/assets/assets.json", ["assets.json"]),
        ("src/movefree/viz/plots.py and viz/hero.py", ["viz/plots.py", "viz/hero.py"]),
        (f"[log]: https://github.com/rparak/MoveFree/blob/{'b' * 40}/docs/PROGRESS.md", []),
        ("[log](https://github.com/rparak/MoveFree/blob/main/docs/DECISIONS.md)", ["DECISIONS.md"]),
        (f"[log](https://github.com/rparak/MoveFree/blob/{'a' * 40}/docs/DECISIONS.md)", []),
        ("configs/viz/render.yaml, CLAUDE.md, CLAUDE.local.md, AGENTS.md", []),
        ("docs/SPEC.md and my_project.md", []),
    ],
)
def test_names_of_deleted_files_are_found_outside_permalinks(text: str, found: list[str]) -> None:
    assert references(text) == found


def test_no_tracked_file_refers_to_a_deleted_file() -> None:
    found = {
        name: hits
        for name in tracked()
        if name not in ALLOWED_FILES
        and (text := text_of(name)) is not None
        and (hits := references(text))
    }

    assert found == {}


def test_deleted_files_are_gone_and_claude_md_only_imports_the_agent_rules() -> None:
    files = set(tracked())

    assert not any(DELETED.search(name) for name in files - {THIS_FILE})
    assert (REPO / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md\n"
