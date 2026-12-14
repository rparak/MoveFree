"""Every relative link of the tracked Markdown files points to a tracked file or folder.

Links are relative (``docs/SPEC.md``), so that they work on every branch and in
every clone; an absolute link to the repository on GitHub belongs only in the
release notes. A permalink to a file at a full commit hash is allowed: it points
to the same content on every branch, as the decision records do with the log of
the development.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

REPO = Path(__file__).resolve().parents[2]
FENCE = re.compile(r"^ {0,3}(```|~~~).*?^ {0,3}\1[^\n]*$", re.M | re.S)
INLINE = re.compile(r"\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+[\"'(][^)]*)?\)")
REFERENCE = re.compile(r"^ {0,3}\[[^\]]+\]:\s*(<[^>]*>|\S+)", re.M)
ATTRIBUTE = re.compile(r"\b(src|srcset|href)\s*=\s*([\"'])(.*?)\2", re.I)
SCHEME = re.compile(r"[a-z][a-z0-9+.-]*:", re.I)
REPOSITORY_URL = re.compile(
    r"github\.com/rparak/MoveFree/(?:blob|tree|raw)/(?![0-9a-f]{40}/)"
    r"|raw\.githubusercontent\.com/rparak/MoveFree/(?![0-9a-f]{40}/)",
    re.I,
)
"""A link to a branch or a tag of the repository; one at a full commit hash is a permalink."""


def tracked() -> list[str]:
    """The files that git tracks, relative to the repository."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607 - git from the PATH, as in CI
        cwd=REPO,
        capture_output=True,
        check=True,
    )
    return [name for name in result.stdout.decode().split("\0") if name]


FILES = tracked()
MARKDOWN = sorted(name for name in FILES if name.endswith(".md"))
TARGETS = frozenset(FILES) | {str(parent) for name in FILES for parent in Path(name).parents}


def links(text: str) -> list[str]:
    """The relative links of a Markdown text, outside its fenced code blocks.

    Inline links (with or without a title or angle brackets), reference
    definitions and the ``src``, ``srcset`` and ``href`` attributes of HTML are
    read; anchors and queries are dropped and the paths are unquoted.

    Raises:
        AssertionError: If an inline link is in a form that is not read.
    """
    text = FENCE.sub("", text)
    inline = INLINE.findall(text)
    assert len(inline) == text.count("]("), "an inline link in a form that is not read"
    found = inline + REFERENCE.findall(text)
    for name, _, value in ATTRIBUTE.findall(text):
        if name.lower() == "srcset":
            found += [candidate.split()[0] for candidate in value.split(",") if candidate.strip()]
        else:
            found.append(value)
    relative = []
    for link in found:
        link = link.removeprefix("<").removesuffix(">")  # noqa: PLW2901 - <path with spaces>
        if SCHEME.match(link) or link.startswith("#"):
            continue
        relative.append(unquote(re.split(r"[#?]", link, maxsplit=1)[0]))
    return relative


def resolve(document: str, link: str) -> str:
    """The path of a link relative to the repository; a leading ``/`` is its root."""
    base = Path() if link.startswith("/") else Path(document).parent
    return os.path.normpath(base / link.lstrip("/"))


@pytest.mark.parametrize("document", MARKDOWN)
def test_every_relative_link_resolves(document: str) -> None:
    for link in links((REPO / document).read_text(encoding="utf-8")):
        target = resolve(document, link)
        assert target in TARGETS, f"{document}: {link} does not resolve"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('[a](docs/a.md "Title")', ["docs/a.md"]),
        ("[a](<docs/my file.md>)", ["docs/my file.md"]),
        ("[a](docs/my%20file.md#part)", ["docs/my file.md"]),
        ("[a]: docs/a.md 'Title'", ["docs/a.md"]),
        ("<img SRC = 'a.png'>", ["a.png"]),
        ('<source srcset="a.png 1x, b.png 2x">', ["a.png", "b.png"]),
        ("[a](a.png?raw=true) [b](https://example.com) [c](#anchor)", ["a.png"]),
        ("```\n[a](skipped.md)\n```\n[b](kept.md)", ["kept.md"]),
        ("use ``` inline [a](kept.md) and ``` again", ["kept.md"]),
    ],
)
def test_links_reads_every_form(text: str, expected: list[str]) -> None:
    assert links(text) == expected


def test_a_link_in_a_form_that_is_not_read_fails() -> None:
    with pytest.raises(AssertionError, match="not read"):
        links("[a](docs/a b.md)")


@pytest.mark.parametrize(
    ("url", "is_branch_or_tag"),
    [
        ("https://github.com/rparak/MoveFree/blob/main/docs/SPEC.md", True),
        ("https://github.com/rparak/MoveFree/tree/v1.0.0/docs", True),
        ("https://github.com/rparak/MoveFree/blob/17a6776/docs/SPEC.md", True),
        ("https://raw.githubusercontent.com/rparak/MoveFree/main/README.md", True),
        (f"https://github.com/rparak/MoveFree/blob/{'a1' * 20}/docs/SPEC.md", False),
        (f"https://raw.githubusercontent.com/rparak/MoveFree/{'a1' * 20}/README.md", False),
        ("https://github.com/rparak/MoveFree/compare/a...HEAD", False),
    ],
)
def test_a_link_to_a_branch_or_tag_is_told_from_a_permalink(
    url: str, is_branch_or_tag: bool
) -> None:
    assert bool(REPOSITORY_URL.search(url)) is is_branch_or_tag


@pytest.mark.parametrize("document", MARKDOWN)
def test_no_markdown_file_links_to_a_branch_or_tag_of_the_repository(document: str) -> None:
    assert not REPOSITORY_URL.search((REPO / document).read_text(encoding="utf-8"))


def test_the_readme_has_no_semicolon_outside_code() -> None:
    text = FENCE.sub("", (REPO / "README.md").read_text(encoding="utf-8"))
    prose = re.sub(r"(`+)[^\n]*?\1|&[A-Za-z0-9#]+;", "", text)  # code spans and entities
    lines = [line for line in prose.splitlines() if ";" in line]
    assert not lines, f"semicolons in the README: {lines}"
