"""Filesystem locations, resolved from the environment.

Datasets, model weights and surprisal sequences are large enough that where they
live is the operator's choice, so every path is overridable and falls back to the
source tree only when nothing is set.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR_ENV = "NOVEL_POPULARITY_DATA_DIR"
OUTPUT_DIR_ENV = "NOVEL_POPULARITY_OUTPUT_DIR"


def _dir_from_env(env_var: str, default: Path) -> Path:
    return Path(os.environ.get(env_var, default)).expanduser()


def data_dir() -> Path:
    """Inputs: corpora, Goodreads dumps, anything downloaded."""
    return _dir_from_env(DATA_DIR_ENV, _REPO_ROOT / "data")


def output_dir() -> Path:
    """Outputs: surprisal sequences, feature tables, figures."""
    return _dir_from_env(OUTPUT_DIR_ENV, _REPO_ROOT / "outputs")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def today() -> str:
    """Today, for naming a new run. Called by scripts, never by library code:
    a run's date comes from its manifest once the directory exists."""
    return datetime.date.today().isoformat()


def slugify(value: str) -> str:
    """Lowercase and path-safe. This names a directory, so it has to be stable."""
    return re.sub(r"[^a-z0-9.]+", "-", value.lower()).strip("-")


@dataclass(frozen=True)
class Run:
    """One directory of outputs, named for the settings that produced them.

    Outputs produced under different settings must not share a directory: a
    rescore under new preprocessing overwrites the old sequences file by file,
    after which the earlier results cannot be reproduced and nothing records that
    they are gone.

    ``settings`` is the whole set, written to the manifest and compared against it
    when a run is resolved. ``name_parts`` is the subset that goes into the
    directory name, chosen for legibility rather than completeness.
    """

    kind: str
    date: str
    name_parts: tuple[str, ...]
    settings: dict[str, object]

    @property
    def slug(self) -> str:
        return "_".join([self.date, *(slugify(part) for part in self.name_parts)])

    @property
    def directory(self) -> Path:
        return output_dir() / self.kind / self.slug

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"

    def save(self) -> Run:
        """Create the directory and write the manifest if it is not there yet."""
        ensure_dir(self.directory)
        if not self.manifest_path.exists():
            self.manifest_path.write_text(
                json.dumps(
                    {"kind": self.kind, "date": self.date, "settings": _normalise(self.settings)},
                    indent=1,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
        return self


def _normalise(settings: dict[str, object]) -> dict[str, object]:
    """Settings as they survive JSON, so a manifest and live settings compare
    like with like."""
    loaded: dict[str, object] = json.loads(json.dumps(settings, sort_keys=True))
    return loaded


def resolve_run(
    kind: str, settings: dict[str, object], name_parts: tuple[str, ...], *, date: str
) -> Run:
    """The run holding these settings, dated when it was first created.

    Existing manifests are searched first, so the date in a directory name is the
    date the run started and does not move when it is resumed or read. Only a
    genuinely new set of settings gets a directory dated today.
    """
    wanted = _normalise(settings)
    root = output_dir() / kind
    for manifest_path in sorted(root.glob("*/manifest.json")):
        try:
            record = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("unreadable manifest %s, ignoring it", manifest_path)
            continue
        if record.get("settings") == wanted:
            return Run(kind, str(record["date"]), name_parts, settings)
    return Run(kind, date, name_parts, settings)
