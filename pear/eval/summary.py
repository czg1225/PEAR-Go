"""What an evaluation's records say: the success rate and its cost in tokens."""

from collections import defaultdict
from statistics import fmean
from typing import Any


def token_summary(records: list[dict[str, Any]]) -> dict[str, float | None]:
    """The records' token costs: generated tokens an episode (and a success), the context a turn was generated from
    (what Action-aware Context Dropping left of it, context_prompt_tokens, where an episode ran with it; the full
    context besides) and an episode's peak context (a turn's context and what it generated)."""
    generated, success_generated, used, full, peaks = [], [], [], [], []

    for record in records:
        counts = record["tokens"]
        turns = counts["generated"]
        context = (record.get("extra_fields") or {}).get("context_prompt_tokens") or counts["context"]
        generated.append(sum(turns))
        if record["score"] > 0:
            success_generated.append(sum(turns))
        used.extend(context[: len(turns)])
        full.extend(counts["context"])
        if turns:
            peaks.append(max(c + g for c, g in zip(context, turns, strict=False)))

    return {
        "generated_per_episode": mean(generated),
        "generated_per_success": mean(success_generated),
        "context_per_turn": mean(used),
        "full_context_per_turn": mean(full),
        "peak_context_per_episode": mean(peaks),
    }


def summarize(step: int, records: list[dict[str, Any]]) -> dict[str, Any]:
    """The mean score and token costs, overall and per data source."""
    by_source = defaultdict(list)
    for record in records:
        by_source[record["data_source"]].append(record)

    return {
        "step": step,
        **measures(records),
        "by_data_source": {source: measures(group) for source, group in sorted(by_source.items())},
    }


def measures(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "episodes": len(records),
        "score": mean([record["score"] for record in records]),
        "tokens": token_summary(records),
    }


def mean(values: list[float]) -> float | None:
    return float(fmean(values)) if values else None
