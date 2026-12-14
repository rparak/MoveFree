"""The version and the author agree across pyproject.toml, CITATION.cff and the README."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from movefree.config import ReleaseConfig, load_config


@pytest.fixture(scope="module")
def project(repo_root: Path) -> dict[str, Any]:
    return tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]


@pytest.fixture(scope="module")
def citation(repo_root: Path) -> dict[str, Any]:
    return yaml.safe_load((repo_root / "CITATION.cff").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def bibtex(repo_root: Path) -> dict[str, str]:
    """The fields of the BibTeX entry of the README."""
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    (entry,) = re.findall(r"```bibtex\n(.*?)```", readme, re.S)
    return dict(re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", entry, re.M))


def test_the_version_is_the_same_in_every_place(
    repo_root: Path, project: dict[str, Any], citation: dict[str, Any], bibtex: dict[str, str]
) -> None:
    version = project["version"]
    release = load_config(repo_root / "configs" / "release" / f"v{version}.yaml", ReleaseConfig)

    assert version == citation["version"] == release.version == bibtex["version"]


def test_the_author_is_the_same_in_every_place(
    repo_root: Path, project: dict[str, Any], citation: dict[str, Any], bibtex: dict[str, str]
) -> None:
    (author,) = project["authors"]
    (cited,) = citation["authors"]

    assert f"{cited['given-names']} {cited['family-names']}" == author["name"]
    assert cited["email"] == author["email"]
    assert bibtex["author"] == f"{cited['family-names']}, {cited['given-names']}"
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert f"mailto:{author['email']}" in readme
    for name in ("NOTICE", "LICENSE"):
        text = (repo_root / name).read_text(encoding="utf-8")
        assert f"Copyright {bibtex['year']} {author['name']}" in text


def test_the_title_the_licence_and_the_repository_agree(
    repo_root: Path, project: dict[str, Any], citation: dict[str, Any], bibtex: dict[str, str]
) -> None:
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert readme.splitlines()[0] == f"# {citation['title']}"
    assert bibtex["title"] == citation["title"]
    assert project["license"] == citation["license"] == "Apache-2.0"
    assert project["urls"]["Repository"] == citation["repository-code"] == bibtex["url"]
