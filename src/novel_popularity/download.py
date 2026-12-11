"""Fetch one file over HTTP with retries and resumption."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import requests
from tqdm import tqdm

from novel_popularity.config import ensure_dir

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 1 << 20
_MAX_ATTEMPTS = 5
_TIMEOUT = (10.0, 60.0)


def fetch_file(url: str, destination: Path, *, force: bool = False) -> Path:
    """Download ``url`` to ``destination``, resuming a partial transfer where the server allows it.

    The download lands in a ``.part`` file and is renamed only once the server's
    advertised length is fully received, so an interrupted run can never leave
    behind a truncated file that later looks complete.
    """
    if destination.exists() and not force:
        logger.info(
            "%s already present (%.2f MB)", destination.name, destination.stat().st_size / 1024**2
        )
        return destination

    ensure_dir(destination.parent)
    partial = destination.with_suffix(destination.suffix + ".part")
    if force and partial.exists():
        partial.unlink()

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            _fetch(url, partial)
        except (requests.RequestException, OSError) as exc:
            if attempt == _MAX_ATTEMPTS:
                raise RuntimeError(f"giving up on {url} after {attempt} attempts") from exc
            backoff = 2.0**attempt
            logger.warning("%s: %s (attempt %d, retrying in %.0fs)", url, exc, attempt, backoff)
            time.sleep(backoff)
        else:
            partial.rename(destination)
            return destination

    raise AssertionError("unreachable")


def _fetch(url: str, partial: Path) -> None:
    """Stream ``url`` into ``partial``, continuing from whatever is already there."""
    have = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}

    with requests.get(url, headers=headers, stream=True, timeout=_TIMEOUT) as response:
        if have and response.status_code == requests.codes.ok:
            # Server ignored the range request; start over rather than append.
            have = 0
        elif response.status_code not in (requests.codes.ok, requests.codes.partial):
            response.raise_for_status()

        remaining = int(response.headers.get("Content-Length", 0))
        mode = "ab" if have else "wb"
        with (
            partial.open(mode) as f,
            tqdm(
                total=remaining + have,
                initial=have,
                unit="B",
                unit_scale=True,
                desc=partial.stem,
            ) as progress,
        ):
            for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                f.write(chunk)
                progress.update(len(chunk))

    written = partial.stat().st_size
    expected = have + remaining
    if remaining and written != expected:
        raise OSError(f"incomplete transfer: {written} of {expected} bytes")
