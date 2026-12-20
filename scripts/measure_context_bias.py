"""How a short context and the window's first token shift surprisal; see docs/measurement-log.md.

The same 64 target tokens are scored after contexts of several lengths, with nothing, ``<s>``
or ``<|endoftext|>`` before the context. Results go to outputs/measurements/context_bias/.

rye run python scripts/measure_context_bias.py --model ai-forever/mGPT \
    --revision 40897bd7c8b47a76802c411108ca6220438b8b40 --n-books 20 --seed 20261213
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from novel_popularity.config import ensure_dir, output_dir, today
from novel_popularity.corpus import GutenbergCorpus
from novel_popularity.corpus.gutenberg import html_path
from novel_popularity.corpus.gutenberg_html import EXTRACTION_VERSION, extract_body

CONTEXTS = (32, 64, 128, 192, 256, 320, 384, 440)
TARGET = 64
ANCHORS_PER_BOOK = 20
FIRST_ANCHOR = 1_000
"""Skip the opening, which the windows of a real run also see with little context."""


def book_text(text_id: int) -> str:
    extraction = extract_body(html_path(text_id).read_text(encoding="utf-8"))
    return "\n".join(p for _, paragraphs in extraction.chapters for p in paragraphs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--n-books", type=int, default=20)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=getattr(torch, args.dtype), device_map="cuda"
    )
    model.eval()  # type: ignore[no-untyped-call]  # transformers leaves eval() unannotated
    starts: dict[str, list[int]] = {
        "none": [],
        "bos": [int(tokenizer.bos_token_id)],
        "endoftext": [int(tokenizer.eos_token_id)],
    }

    books = GutenbergCorpus().sample(args.n_books, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    records: list[dict[str, object]] = []
    started = time.monotonic()
    for text_id in (int(t) for t in books["text_id"]):
        ids = tokenizer(book_text(text_id), add_special_tokens=False)["input_ids"]
        last = len(ids) - TARGET
        anchors = sorted(rng.choice(np.arange(FIRST_ANCHOR, last), ANCHORS_PER_BOOK, False))
        for anchor in (int(a) for a in anchors):
            for start_name, start_ids in starts.items():
                for context in CONTEXTS:
                    window = start_ids + ids[anchor - context : anchor + TARGET]
                    tensor = torch.tensor([window], device="cuda")
                    with torch.inference_mode():
                        logits = model(input_ids=tensor).logits[0, -TARGET - 1 : -1].float()
                    log_probs = torch.log_softmax(logits, dim=-1)
                    targets = tensor[0, -TARGET:].unsqueeze(-1)
                    surprisal = -log_probs.gather(-1, targets).squeeze(-1)
                    records.append(
                        {
                            "text_id": text_id,
                            "anchor": anchor,
                            "start": start_name,
                            "context": context,
                            "mean_surprisal": float(surprisal.mean()),
                        }
                    )
        logging.info("book %s done (%.0fs)", text_id, time.monotonic() - started)

    run = ensure_dir(output_dir() / "measurements" / "context_bias" / today())
    name = f"{args.model.replace('/', '_')}-{args.revision[:7]}-{args.dtype}-seed{args.seed}"
    out = Path(run) / f"{name}.json"
    out.write_text(
        json.dumps(
            {
                "settings": vars(args)
                | {
                    "contexts": CONTEXTS,
                    "target": TARGET,
                    "anchors_per_book": ANCHORS_PER_BOOK,
                    "first_anchor": FIRST_ANCHOR,
                    "corpus": GutenbergCorpus().label,
                    "extraction": EXTRACTION_VERSION,
                    "seconds": time.monotonic() - started,
                },
                "records": records,
            }
        ),
        encoding="utf-8",
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
