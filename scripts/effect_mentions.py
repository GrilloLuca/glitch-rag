"""Counts the reviews that mention each effect of config/effects.toml.

Prints numbers only, no review text. A review counts once per effect, however many
times it names it; duplicate texts count separately, since each is a different user.

    uv run python -m scripts.effect_mentions
"""

import json
from collections import Counter

from app.config import get_settings
from app.effects import EffectMatcher, load_effects


def main() -> None:
    settings = get_settings()
    effects = load_effects(settings.effects_file)
    matcher = EffectMatcher(effects)
    path = settings.index_dir / "reviews.jsonl"

    per_effect: Counter[str] = Counter()
    reviews = with_mentions = pairs = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            reviews += 1
            mentioned = matcher.mentions(json.loads(line)["text"])
            per_effect.update(mentioned)
            pairs += len(mentioned)
            with_mentions += bool(mentioned)

    print(f"{path}: {reviews} reviews, {with_mentions} mention an effect, {pairs} review-effect pairs\n")
    print(f"{'Effect':<10} {'Reviews':>7}")
    for effect in sorted(effects, key=lambda e: (-per_effect[e.name], e.name)):
        print(f"{effect.name:<10} {per_effect[effect.name]:>7}")


if __name__ == "__main__":
    main()
