"""How often each book's text appears in a public pretraining corpus.

The contour effect on readership survives genre and author centring and dies
when the first one percent of each book is trimmed. The explanation this project
has feared from the start is that the opening is where memorisation is: a model
that has seen "It is a truth universally acknowledged" a few hundred times
assigns it almost nothing, which digs a trough at position zero and makes the
contour rise — in exactly the books whose openings are famous, which are the
books people read. Predictor and outcome would then be joined through how often
a text has been reproduced rather than through anything about the text.

Reproduction volume is measurable. The infini-gram API indexes Dolma 1.7,
RedPajama and the Pile, and returns how many times an exact string occurs. On
the Pride and Prejudice opening it returns 454 against 0 for a novel nobody
reads, so it discriminates at the scale needed.

**This does not need Olmo 3.** RESEARCH.md proposed switching models so that the
index would match the model's own training data, but no index of Dolma 3 exists,
and the ones that do exist can be queried against the corpus as it stands. What
they measure is not "what Qwen saw" but "how much has this passage been
reproduced", and that latent quantity is what drives memorisation in any model
and popularity at the same time. Matching the index to the model would be
stronger; this is available now and tests the same mechanism.

Queries carry a few dozen words of public-domain fiction to a public API, and
nothing else.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable

logger = logging.getLogger(__name__)

ENDPOINT = "https://api.infini-gram.io/"
DEFAULT_INDEX = "v4_dolma-v1_7_llama"
"""Dolma 1.7. Not the corpus of any model used here — no index of Dolma 3
exists — so this is a measure of how reproduced a passage is, not of what one
model read."""

N_WORDS = 20
"""Words per probe. Long enough that a match is the book rather than a common
phrase, short enough to survive the whitespace collapsing in preprocessing."""

MAX_ATTEMPTS = 5
BASE_DELAY = 1.0
TIMEOUT = 30.0


Payload = dict[str, object]
Response = dict[str, object]


def _post(payload: Payload, *, timeout: float) -> Response:
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result: dict[str, object] = json.load(response)
    return result


def count_occurrences(
    text: str,
    *,
    index: str = DEFAULT_INDEX,
    max_attempts: int = MAX_ATTEMPTS,
    base_delay: float = BASE_DELAY,
    timeout: float = TIMEOUT,
    post: Callable[..., Response] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int | None:
    """Occurrences of ``text`` in ``index``, or None if the API would not say.

    Retries with exponential backoff on transport failures, because a batch of
    several thousand probes will meet a timeout or a rate limit at some point and
    losing the whole run to one of them is not acceptable. An error the API
    reports in its own response body is not retried: a malformed query will be
    malformed again.
    """
    caller = post or _post
    for attempt in range(max_attempts):
        try:
            result = caller({"index": index, "query_type": "count", "query": text}, timeout=timeout)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            delay = base_delay * 2**attempt
            logger.warning("attempt %d failed (%s); waiting %.1fs", attempt + 1, exc, delay)
            sleep(delay)
            continue

        if "error" in result:
            logger.warning("api refused the query: %s", result["error"])
            return None
        count = result.get("count")
        return int(count) if isinstance(count, int | float) else None

    logger.error("gave up after %d attempts", max_attempts)
    return None


N_PROBES = 5
STRIDE = 12
"""Probes per region, and the words between their starting points.

One probe per region does not work, and the failure is silent. Walking the
opening of Pride and Prejudice in twenty-word windows returns 0, 328, 30, 94,
248, 0 — the zeros are a heading caught in the window and a stray brace from the
transcription, not an absence from the corpus. A single probe therefore cannot
distinguish an unreproduced book from a formatting collision, and it lands on the
collision for exactly the most reproduced text in English.

Several overlapping probes and an average over them is robust to that: a
mismatch costs one probe instead of the book."""


def probe_set(
    prose: str,
    *,
    start: int = 0,
    n_words: int = N_WORDS,
    n_probes: int = N_PROBES,
    stride: int = STRIDE,
) -> dict[str, list[str]]:
    """Overlapping passages from the start of the narrative and from the middle.

    ``start`` is a character offset and has to be supplied rather than guessed.
    Probing from the first word measures front matter: the paragraph filter keeps
    anything of five words or more, and in the text that was actually scored
    Pride and Prejudice begins "PREFACE. List of Illustrations. Chapter: I., II.,
    III." while Jane Eyre begins with a notice about its illustrations. A fixed
    word skip does not fix it either — at word 150 those two are inside a
    critical preface and an address to publishers. Front matter runs to 26% of a
    book at the ninetieth percentile. Callers take the offset from
    ``chapters.prose_and_boundaries``, whose first boundary is chapter one.

    The middle region is the control that makes the opening mean anything. A book
    quoted and excerpted everywhere is reproduced throughout, and the mechanism
    at issue is specifically an opening reproduced more than the book around it.
    """
    words = prose[start:].split()
    span = stride * (n_probes - 1) + n_words
    if len(words) < 3 * span:
        return {}
    middle = len(words) // 2
    return {
        region: [
            " ".join(words[base + i * stride : base + i * stride + n_words])
            for i in range(n_probes)
        ]
        for region, base in (("opening", 0), ("middle", middle))
    }


Counter = Callable[[str], int | None]


def region_counts(
    passages: list[str], *, index: str = DEFAULT_INDEX, count: Counter | None = None
) -> list[int]:
    """Counts for every passage the API answered for, dropping the rest.

    Dropped rather than zero-filled: zero is a real answer here — an unreproduced
    passage — so recording a failure as one would understate reproduction exactly
    where the API struggled.
    """
    counter = count or (lambda passage: count_occurrences(passage, index=index))
    answered = [counter(passage) for passage in passages]
    return [value for value in answered if value is not None]
