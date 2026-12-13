"""The commands of the README and the guides name scripts, options and configs that exist.

The short commands run in full in the example tests and the quickstart test; the
long ones (a dataset, a training, a full benchmark) cannot run in CI. Each
command is checked here instead: its script exists, every option it gives is one
that the script's ``--help`` lists, a complete command gives every option the
script requires, every config it names exists, a setting or a model it names is
one of its evaluation config, and a stored run it names is one of the release.
"""

from __future__ import annotations

import functools
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import NamedTuple

import pytest

from movefree.config import EvaluationConfig, ReleaseConfig, load_config

DOCUMENTS = (
    "README.md",
    "docs/BENCHMARK.md",
    "docs/TRAINING.md",
    "docs/REPRODUCE.md",
    "docs/MODEL_CARD.md",
    "CONTRIBUTING.md",
    "AGENTS.md",
)
# A module constant rather than the repo_root fixture: the commands are collected
# before any fixture exists.
REPO = Path(__file__).resolve().parents[2]
SHELLS = ("bash", "sh", "shell", "console", "zsh")
SCRIPT = re.compile(r"^(?:mj)?python (?:-m \S+ )?((?:scripts|examples)/\w+\.py)(?![\w.])")
PREFIX = re.compile(r"^(?:\w+=\S+\s+|cd \S+\s*&&\s*)+")
INLINE = re.compile(r"`((?:(?:mj)?python )?(?:scripts|examples)/\w+\.py(?: [^`]*)?)`")
RUN = re.compile(r"runs/(20\d\d-\d\d-\d\d_\d{4}_\w+)")
OPTION_LINE = re.compile(r"^\s+(?:-\w(?: \S+)?, )?(--[\w-]+)", re.M)
VERSION = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
RELEASE_CONFIG = f"configs/release/v{VERSION}.yaml"


class Command(NamedTuple):
    """A command of a document."""

    document: str
    text: str
    complete: bool
    """Whether it is meant to run as written, so that every required option is in it."""


def commands(document: str) -> list[Command]:
    """The commands of the shell blocks and of the inline code of a document.

    Raises:
        AssertionError: If a line of a shell block names a script but is no
            command that the check can read.
    """
    text = (REPO / document).read_text(encoding="utf-8")
    found = []
    for block in re.findall(rf"```(?:{'|'.join(SHELLS)})\n(.*?)```", text, re.S):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line, comments=True)
            command = PREFIX.sub("", shlex.join(words)) if words else ""
            if re.search(r"(scripts|examples)/\w+\.py", command):
                assert SCRIPT.match(command), f"{document}: cannot read the command {line!r}"
                found.append(Command(document, command, complete=True))
    for code in INLINE.findall(text):
        complete = code.startswith(("python ", "mjpython "))
        command = code if complete else f"python {code}"
        found.append(Command(document, command, complete=complete))
    return found


ALL = sorted({command for document in DOCUMENTS for command in commands(document)})


@functools.cache
def help_of(script: str) -> tuple[frozenset[str], frozenset[str]]:
    """The options that a script's ``--help`` lists, and those it requires."""
    result = subprocess.run(  # noqa: S603 - our own scripts
        [sys.executable, script, "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    usage = result.stdout.split("\n\n", 1)[0]
    required = usage
    while re.search(r"\[[^\[\]]*\]|\([^()]*\)", required):
        required = re.sub(r"\[[^\[\]]*\]|\([^()]*\)", "", required)
    listed = set(OPTION_LINE.findall(result.stdout)) | set(re.findall(r"--[\w-]+", usage))
    return frozenset(listed), frozenset(re.findall(r"--[\w-]+", required))


@functools.cache
def released_runs() -> frozenset[str]:
    """Every stored run that the archives of the release hold."""
    release = load_config(REPO / RELEASE_CONFIG, ReleaseConfig)
    report = (REPO / release.report_config).read_text(encoding="utf-8")
    named = re.findall(r"\b20\d\d-\d\d-\d\d_\d{4}_\w+", report)
    return frozenset(
        {*release.models, release.report_run, release.figures_run, release.path_quality_run}
        | set(named)
    )


def words_of(command: str) -> list[str]:
    """The words of a command, with ``<placeholders>`` kept whole and ``--a=b`` split."""
    words = []
    for word in shlex.split(command.replace("<", "'<").replace(">", ">'")):
        word = word.strip("[]")  # noqa: PLW2901 - an optional option, as in [--model <m>]
        words.extend(word.split("=", 1) if word.startswith("--") else [word])
    return words


def test_the_documents_show_commands() -> None:
    assert {command.document for command in ALL} == set(DOCUMENTS)


@pytest.mark.parametrize("command", ALL, ids=lambda command: f"{command.document}:{command.text}")
def test_a_command_names_a_script_its_options_and_configs_that_exist(command: Command) -> None:
    document = command.document
    script = SCRIPT.match(command.text).group(1)
    assert (REPO / script).is_file(), f"{document}: {script} does not exist"
    words = words_of(command.text)
    listed, required = help_of(script)
    for word in words:
        if word.startswith("--"):
            assert word in listed, f"{document}: {script} has no option {word}"
        if word.startswith("configs/") and "<" not in word:
            assert (REPO / word).is_file(), f"{document}: {word} does not exist"
        for run in RUN.findall(word):
            assert run in released_runs(), f"{document}: {run} is no run of the release"
    if command.complete:
        missing = required - set(words)
        assert not missing, f"{document}: {script} needs {sorted(missing)}"
    if "--config" in words and "<" not in words[words.index("--config") + 1]:
        config_path = REPO / words[words.index("--config") + 1]
        if "evaluation" in config_path.relative_to(REPO / "configs").parts:
            config = load_config(config_path, EvaluationConfig)
            for option, names in (
                ("--setting", {setting.name for setting in config.settings}),
                ("--model", {model.name for model in config.models}),
            ):
                if option in words and "<" not in words[words.index(option) + 1]:
                    assert words[words.index(option) + 1] in names, (
                        f"{document}: {option} {words[words.index(option) + 1]} is not in "
                        f"{config_path.name}"
                    )


@pytest.mark.parametrize("document", DOCUMENTS)
def test_every_release_a_document_fetches_is_the_current_one(document: str) -> None:
    for command in commands(document):
        words = words_of(command.text)
        if "--release" in words:
            assert words[words.index("--release") + 1] == RELEASE_CONFIG, (
                f"{document}: {command.text}"
            )
