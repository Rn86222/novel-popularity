"""Data and output locations from the environment, and run directories named by their settings."""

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
    """Outputs: corpus draws, preprocessed prose, surprisal sequences."""
    return _dir_from_env(OUTPUT_DIR_ENV, _REPO_ROOT / "outputs")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def today() -> str:
    """Today, for naming a new run."""
    return datetime.date.today().isoformat()


def slugify(value: str) -> str:
    """Lowercase and path-safe."""
    return re.sub(r"[^a-z0-9.]+", "-", value.lower()).strip("-")


@dataclass(frozen=True)
class Run:
    """One output directory per set of settings; ``name_parts`` go into its name."""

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
        if self.manifest_path.exists():
            recorded = json.loads(self.manifest_path.read_text(encoding="utf-8")).get("settings")
            if recorded != _normalise(self.settings):
                raise RuntimeError(f"{self.directory} holds a run with other settings")
        else:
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
    """Settings as they survive a JSON round trip."""
    loaded: dict[str, object] = json.loads(json.dumps(settings, sort_keys=True))
    return loaded


def resolve_run(
    kind: str, settings: dict[str, object], name_parts: tuple[str, ...], *, date: str
) -> Run:
    """The existing run with these settings, or a new one dated ``date``."""
    wanted = _normalise(settings)
    root = output_dir() / kind
    for manifest_path in sorted(root.glob("*/manifest.json")):
        try:
            record = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("unreadable manifest %s, ignoring it", manifest_path)
            continue
        if record.get("settings") == wanted:
            found = Run(kind, str(record["date"]), name_parts, settings)
            suffix = manifest_path.parent.name.removeprefix(found.slug).lstrip("_")
            return Run(kind, found.date, (*name_parts, suffix), settings) if suffix else found
    run = Run(kind, date, name_parts, settings)
    # Settings the name leaves out (such as which draw was scored) get a numbered directory.
    number = 2
    while run.manifest_path.exists():
        run = Run(kind, date, (*name_parts, str(number)), settings)
        number += 1
    return run
