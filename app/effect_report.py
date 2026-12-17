"""The per-effect figures an agent tool returns, read from the classified mentions.

Built from data/effect_mentions.jsonl (review ids and labels only, no text), which
scripts/classify_effects.py writes once, offline: aggregate questions are answered
from all the reviews that name an effect, not from the few a search retrieves.
"""

import json
import math
from pathlib import Path

from app.config import Settings
from app.effect_analysis import EffectOpinion, EffectStats, effect_stats
from app.effects import Effect, load_effects

MIN_MENTIONS = 10


def load_opinions(path: Path) -> list[EffectOpinion]:
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    return [EffectOpinion(**{key: row[key] for key in EffectOpinion.model_fields}) for row in rows]


def share_range(hits: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson interval of hits/total: how far the share could be from the truth."""
    if total == 0:
        return None
    p = hits / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return round(max(0.0, centre - half), 2), round(min(1.0, centre + half), 2)


def _share(hits: int, total: int) -> dict:
    """In percent, as answers quote them: the model copied 0.57 next to 74% otherwise."""
    low, high = share_range(hits, total)
    return {"percent": round(100 * hits / total), "range_95_percent": [round(100 * low), round(100 * high)]}


def _row(stats: EffectStats) -> dict:
    return {
        "effect": stats.effect,
        "mentions": stats.mentions,
        "positive": stats.positive,
        "negative": stats.negative,
        "mixed": stats.mixed,
        "neutral": stats.neutral,
        "bug_reports": stats.bug_reports,
        "feature_requests": stats.feature_requests,
        "positive_share": _share(stats.positive, stats.mentions),
        "negative_share": _share(stats.negative, stats.mentions),
        "bug_share": _share(stats.bug_reports, stats.mentions),
        "request_share": _share(stats.feature_requests, stats.mentions),
    }


RANKED_SHARES = {
    "by_positive_share": "positive_share",
    "by_negative_share": "negative_share",
    "by_bug_share": "bug_share",
    "by_request_share": "request_share",
}


def _ranking(rows: list[dict], share: str) -> dict:
    """Effects by one share, highest first; clear only if the leader's range is above the runner-up's."""
    ordered = sorted(rows, key=lambda row: (-row[share]["percent"], -row["mentions"], row["effect"]))
    clear = len(ordered) > 1 and ordered[0][share]["range_95_percent"][0] > ordered[1][share]["range_95_percent"][1]
    return {"order": [row["effect"] for row in ordered], "leader_is_clear": clear}


RANKED_COUNTS = {
    "by_mentions": "mentions",
    "by_negative": "negative",
    "by_bug_reports": "bug_reports",
    "by_feature_requests": "feature_requests",
}


def _rankings(rows: list[dict]) -> dict:
    """Computed here so the model never sorts: a small model ranked by mentions instead of share.

    Shares answer "which is liked most"; counts answer "which has the most bug reports".
    """
    rankings = {name: _ranking(rows, share) for name, share in RANKED_SHARES.items()}
    for name, count in RANKED_COUNTS.items():
        ordered = sorted(rows, key=lambda row: (-row[count], row["effect"]))
        rankings[name] = {"order": [row["effect"] for row in ordered]}
    return rankings


def effects_report(
    opinions: list[EffectOpinion], effects: list[Effect], min_mentions: int = MIN_MENTIONS
) -> dict:
    """Figures for the effects with at least `min_mentions` reviews; the others by name only.

    Shares come with a 95% range, so a small sample cannot pass for a clear winner.
    """
    stats = effect_stats(opinions, effects)
    rows = [_row(s) for s in stats if s.mentions >= min_mentions]
    return {
        "min_mentions": min_mentions,
        "effects": rows,
        "rankings": _rankings(rows),
        "too_few_mentions": [s.effect for s in stats if 0 < s.mentions < min_mentions],
        "never_mentioned": [s.effect for s in stats if s.mentions == 0],
        "mentions_about_an_effect": sum(s.mentions for s in stats),
        "notes": (
            "Counts cover only reviews that name an effect. Sentiment is the opinion on the "
            "effect, not on the app; a feature request alone is neutral. In a check against 30 "
            "hand-labelled pairs every positive label was right but a few positives were missed, "
            "so positive counts are a lower bound."
        ),
    }


def load_report(settings: Settings) -> dict | None:
    """The report from the configured files, or None if the effects were never classified."""
    if not settings.effect_mentions_file.exists():
        return None
    return effects_report(load_opinions(settings.effect_mentions_file), load_effects(settings.effects_file))
