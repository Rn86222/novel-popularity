"""Scoring metadata for tests."""

from novel_popularity.surprisal import ScoringMetadata


def make_metadata(**overrides: object) -> ScoringMetadata:
    defaults: dict[str, object] = {
        "model_id": "Qwen/Qwen3-1.7B-Base",
        "revision": "a" * 40,
        "tokenizer_id": "Qwen/Qwen3-1.7B-Base",
        "dtype": "bfloat16",
        "device": "cuda",
        "max_position_embeddings": 32768,
        "window_size": 4096,
        "context_prefix": 2048,
        "transformers_version": "5.15.0",
        "torch_version": "2.13.0+cu126",
    }
    return ScoringMetadata(**{**defaults, **overrides})  # type: ignore[arg-type]
