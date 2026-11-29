"""Builds ``docs/support-chat.md``, a one-page project summary for a new thread.

The page is assembled from the project documents and is never edited by hand:
the goal and scope come from ``docs/PROJECT.md``, the status and latest results
from ``docs/PROGRESS.md`` and the decision titles from ``docs/DECISIONS.md``.

Usage:
    python scripts/make_support_chat.py
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
PROJECT_FILE = "PROJECT.md"
PROGRESS_FILE = "PROGRESS.md"
DECISIONS_FILE = "DECISIONS.md"
OUTPUT_FILE = "support-chat.md"

GOAL_SECTION = "Project Goal"
SCOPE_SECTION = "Scope"
STATUS_SECTIONS = ("Current phase", "Phases", "Latest results", "Next step", "Known issues")

_TITLE_HEADING = re.compile(r"^# ")
_SECTION_HEADING = re.compile(r"^## +(?P<title>.+?)(?: +#+)?\s*$")
_CODE_FENCE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_UPDATED_LINE = re.compile(r"^Updated:[ \t]*(?P<date>\d{4}-\d{2}-\d{2})[ \t]*$", re.MULTILINE)

logger = logging.getLogger("make_support_chat")


class SupportChatError(RuntimeError):
    """Raised when a source document lacks a part the summary needs."""


def _fence_state(line: str, open_fence: str | None) -> str | None:
    """Returns the code fence that is open after a line, or ``None`` outside code.

    Follows CommonMark: a block is closed only by a fence of the same character
    that is at least as long as the opening one and carries no info string.
    """
    match = _CODE_FENCE.match(line)
    if not match:
        return open_fence
    fence, info = match.group("fence"), match.group("info")
    if open_fence is None:
        # A backtick fence cannot have backticks in its info string; such a
        # line is inline code, not the start of a block.
        return None if fence[0] == "`" and "`" in info else fence
    closes = fence[0] == open_fence[0] and len(fence) >= len(open_fence) and not info.strip()
    return None if closes else open_fence


def split_sections(text: str) -> dict[str, str]:
    """Splits a Markdown document into its level-2 sections.

    Headings inside fenced code blocks are ignored, so templates quoted in a
    document do not count as sections. A level-1 heading ends the section
    before it.

    Args:
        text: Markdown source.

    Returns:
        Section titles mapped to their bodies, in document order.

    Raises:
        SupportChatError: If two sections share a title or a code block is
            never closed.
    """
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    open_fence: str | None = None
    for line in text.splitlines():
        was_in_code = open_fence is not None
        open_fence = _fence_state(line, open_fence)
        heading = None if was_in_code or open_fence else _SECTION_HEADING.match(line)
        if heading:
            title = heading.group("title")
            if title in sections:
                raise SupportChatError(f"duplicate section {title!r}")
            current = sections.setdefault(title, [])
        elif not was_in_code and open_fence is None and _TITLE_HEADING.match(line):
            current = None
        elif current is not None:
            current.append(line)
    if open_fence is not None:
        raise SupportChatError(f"code block opened with {open_fence} is never closed")
    return {title: "\n".join(lines).strip() for title, lines in sections.items()}


def find_section(sections: dict[str, str], prefix: str, source: str) -> tuple[str, str]:
    """Finds the single non-empty section whose title starts with a prefix.

    Args:
        sections: Sections of one document, as returned by ``split_sections``.
        prefix: Start of the wanted title, e.g. ``Latest results``.
        source: Name of the document, for error messages.

    Returns:
        The full title and the body of the section.

    Raises:
        SupportChatError: If no section, several sections or an empty section match.
    """
    matches = [(title, body) for title, body in sections.items() if title.startswith(prefix)]
    if len(matches) != 1:
        raise SupportChatError(
            f"{source}: expected exactly one section starting with {prefix!r}, found {len(matches)}"
        )
    title, body = matches[0]
    if not body:
        raise SupportChatError(f"{source}: section {title!r} is empty")
    return title, body


def build_support_chat(project: str, progress: str, decisions: str) -> str:
    """Assembles the summary page from the three source documents.

    Args:
        project: Content of ``docs/PROJECT.md``.
        progress: Content of ``docs/PROGRESS.md``.
        decisions: Content of ``docs/DECISIONS.md``.

    Returns:
        The Markdown text of ``docs/support-chat.md``.

    Raises:
        SupportChatError: If a required section, the ``Updated:`` line or the
            decision headings are missing.
    """
    project_sections = _sections_of(project, PROJECT_FILE)
    _, goal = find_section(project_sections, GOAL_SECTION, PROJECT_FILE)
    _, scope = find_section(project_sections, SCOPE_SECTION, PROJECT_FILE)

    updated = _UPDATED_LINE.search(progress)
    if not updated:
        raise SupportChatError(f"{PROGRESS_FILE}: missing the 'Updated: YYYY-MM-DD' line")
    progress_sections = _sections_of(progress, PROGRESS_FILE)
    status = [find_section(progress_sections, name, PROGRESS_FILE) for name in STATUS_SECTIONS]

    decision_titles = list(_sections_of(decisions, DECISIONS_FILE))
    if not decision_titles:
        raise SupportChatError(f"{DECISIONS_FILE}: no decisions found")

    parts = [
        "<!-- Generated by scripts/make_support_chat.py. Do not edit by hand. -->",
        "# MoveFree – Support Context",
        "Paste this page into a new thread. It is generated from `docs/PROJECT.md`, "
        "`docs/PROGRESS.md` and `docs/DECISIONS.md`; those files hold the details.",
        "## Goal",
        goal,
        "## Scope",
        scope,
        f"## Status (updated {updated.group('date')})",
    ]
    for title, body in status:
        parts += [f"### {title}", body]
    parts += [
        "## Decisions",
        "Titles only; rationale in `docs/DECISIONS.md`.",
        "\n".join(f"- {title}" for title in decision_titles),
    ]
    return "\n\n".join(parts) + "\n"


def _sections_of(text: str, source: str) -> dict[str, str]:
    """Splits a document into sections, naming the document in errors."""
    try:
        return split_sections(text)
    except SupportChatError as err:
        raise SupportChatError(f"{source}: {err}") from err


def _read(path: Path) -> str:
    """Reads a source document, reporting an unreadable file as a summary error."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as err:
        raise SupportChatError(f"cannot read {path}: {err}") from err


def _write_atomically(path: Path, text: str) -> None:
    """Writes a file through a temporary file so no partial file is left behind."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    """Generates the summary page.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DOCS_DIR,
        help="directory with the source documents and the output (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        text = build_support_chat(
            project=_read(args.docs_dir / PROJECT_FILE),
            progress=_read(args.docs_dir / PROGRESS_FILE),
            decisions=_read(args.docs_dir / DECISIONS_FILE),
        )
    except SupportChatError as err:
        logger.error("error: %s", err)
        return 1

    output = args.docs_dir / OUTPUT_FILE
    try:
        _write_atomically(output, text)
    except OSError as err:
        logger.error("error: cannot write %s: %s", output, err)
        return 1
    logger.info("wrote %s", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
