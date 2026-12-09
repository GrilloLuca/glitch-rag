"""Asks the model, for each review that mentions an effect, its opinion on that effect.

Writes one line per review-effect pair to data/effect_mentions.jsonl (ids and labels,
no review text) and prints the totals per effect. Reviews already in the file are
skipped, so an interrupted run resumes where it stopped.

    uv run python -m scripts.classify_effects --limit 20   # a trial first
    uv run python -m scripts.classify_effects
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

from app.config import get_settings
from app.effect_analysis import EffectOpinion, classify_effects, effect_stats
from app.effects import EffectMatcher, load_effects
from app.llm import LLMClient, LLMError, LLMInvalidOutputError, LLMRateLimitError

OUTPUT = Path("data/effect_mentions.jsonl")
CONCURRENCY = 8
RATE_LIMIT_WAIT_SECONDS = 15
ATTEMPTS = 5


async def classify_with_retry(llm, text, effects) -> list[EffectOpinion]:
    """Waits on rate limits and asks again once more on an invalid answer."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return await classify_effects(llm, text, effects)
        except LLMRateLimitError:
            if attempt == ATTEMPTS:
                raise
            await asyncio.sleep(RATE_LIMIT_WAIT_SECONDS)
        except LLMInvalidOutputError:
            if attempt >= 2:
                raise
    raise AssertionError("unreachable")


def read_existing(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


async def main(limit: int | None) -> None:
    settings = get_settings()
    effects = load_effects(settings.effects_file)
    by_name = {e.name: e for e in effects}
    matcher = EffectMatcher(effects)

    with (settings.index_dir / "reviews.jsonl").open(encoding="utf-8") as file:
        reviews = [json.loads(line) for line in file]
    candidates = [(r, matcher.mentions(r["text"])) for r in reviews]
    candidates = [(r, names) for r, names in candidates if names]

    existing = read_existing(OUTPUT)
    done = {row["review_id"] for row in existing}
    todo = [(r, names) for r, names in candidates if r["id"] not in done][:limit]
    print(f"{len(candidates)} reviews mention an effect; {len(done)} already classified, {len(todo)} to do")

    llm = LLMClient(settings)
    semaphore = asyncio.Semaphore(CONCURRENCY)
    failed = 0
    started = time.perf_counter()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    async def one(review: dict, names: list[str], out) -> None:
        nonlocal failed
        async with semaphore:
            try:
                opinions = await classify_with_retry(llm, review["text"], [by_name[n] for n in names])
            except LLMError as e:  # recorded as failed; a later run retries it
                failed += 1
                print(f"  {review['id']}: {e}")
                return
        for opinion in opinions:
            out.write(json.dumps({"review_id": review["id"], **opinion.model_dump(), "model": llm.model}) + "\n")
        out.flush()

    try:
        # A one-off script: short appended lines, a blocking write is fine here.
        with OUTPUT.open("a", encoding="utf-8") as out:  # noqa: ASYNC230
            await asyncio.gather(*(one(r, names, out) for r, names in todo))
    finally:
        await llm.close()

    elapsed = time.perf_counter() - started
    print(f"classified {len(todo) - failed} reviews in {elapsed:.0f}s, {failed} failed\n")

    rows = read_existing(OUTPUT)
    opinions = [EffectOpinion(**{k: row[k] for k in EffectOpinion.model_fields}) for row in rows]
    not_about = sum(1 for o in opinions if not o.about_effect)
    print(f"{len(opinions)} review-effect pairs, {not_about} not about the effect\n")
    print(
        f"{'Effect':<10} {'Mentions':>8} {'Pos':>4} {'Neg':>4} {'Mixed':>5} {'Neut':>4}"
        f" {'Bugs':>4} {'Reqs':>4} {'Pos %':>6}"
    )
    for s in effect_stats(opinions, effects):
        share = f"{s.positive_share:.0%}" if s.positive_share is not None else "-"
        print(
            f"{s.effect:<10} {s.mentions:>8} {s.positive:>4} {s.negative:>4} {s.mixed:>5}"
            f" {s.neutral:>4} {s.bug_reports:>4} {s.feature_requests:>4} {share:>6}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="classify at most N new reviews")
    asyncio.run(main(parser.parse_args().limit))
