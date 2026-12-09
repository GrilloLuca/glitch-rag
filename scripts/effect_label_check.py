"""Compares the hand labels in data/effect_labels_sheet.md with the model's labels.

about is compared on every pair; sentiment and bug only where both say the review is
about the effect. Prints counts and the codes of the disagreements, no review text.

    uv run python -m scripts.effect_label_check
"""

import json
import re
from collections import Counter
from pathlib import Path

SHEET = Path("data/effect_labels_sheet.md")
SAMPLE = Path("data/effect_labels_sample.jsonl")
MENTIONS = Path("data/effect_mentions.jsonl")

LINE = re.compile(r"^Etichetta (P\d+):(.*)$", re.MULTILINE)
YES = {"si", "sì", "yes", "y", "true"}
NO = {"no", "n", "false"}
SENTIMENTS = {"pos": "positive", "neg": "negative", "mix": "mixed", "neu": "neutral"}


def parse_flag(value: str) -> bool | None:
    value = value.strip().lower()
    return True if value in YES else False if value in NO else None


def parse_line(rest: str) -> dict:
    fields = dict(re.findall(r"(\w+)=(\S*)", rest))
    return {
        "about": parse_flag(fields.get("about", "")),
        "sentiment": SENTIMENTS.get(fields.get("sentiment", "").strip().lower()),
        "bug": parse_flag(fields.get("bug", "")),
        "request": parse_flag(fields.get("richiesta", "")),
        "ambiguous": "ambigua" in rest.lower(),
    }


def agreement(pairs: list[tuple[str, object, object]], name: str) -> None:
    agree = sum(1 for _, human, model in pairs if human == model)
    misses = [code for code, human, model in pairs if human != model]
    print(f"{name:<10} {agree}/{len(pairs)} agree" + (f"  differ: {', '.join(misses)}" if misses else ""))


def main() -> None:
    human = {code: parse_line(rest) for code, rest in LINE.findall(SHEET.read_text(encoding="utf-8"))}
    with SAMPLE.open(encoding="utf-8") as file:
        sample = {row["code"]: (row["review_id"], row["effect"]) for row in map(json.loads, file)}
    with MENTIONS.open(encoding="utf-8") as file:
        model = {(r["review_id"], r["effect"]): r for r in map(json.loads, file)}

    missing = [code for code in sample if human.get(code, {}).get("about") is None]
    if missing:
        print(f"no readable 'about' for: {', '.join(missing)}")

    rows = [(code, human[code], model[sample[code]]) for code in sample if code not in missing]
    agreement([(c, h["about"], m["about_effect"]) for c, h, m in rows], "about")

    both = [(c, h, m) for c, h, m in rows if h["about"] and m["about_effect"]]
    agreement([(c, h["sentiment"], m["sentiment"]) for c, h, m in both], "sentiment")
    agreement([(c, h["bug"], m["bug_report"]) for c, h, m in both], "bug")
    # Requests were flagged by hand only where present: unflagged pairs count as "no".
    agreement([(c, bool(h["request"]), m["feature_request"]) for c, h, m in both], "request")

    print("\nsentiment, hand (rows) x model (columns):")
    labels = ["positive", "negative", "mixed", "neutral"]
    grid = Counter((h["sentiment"], m["sentiment"]) for _, h, m in both)
    print(f"{'':<9}" + "".join(f"{label[:3]:>5}" for label in labels))
    for row in labels:
        print(f"{row:<9}" + "".join(f"{grid[(row, col)]:>5}" for col in labels))

    flagged = {key: sum(1 for _, h, _ in rows if h[key]) for key in ("request", "ambiguous")}
    print(f"\nhand flags: request {flagged['request']}, ambiguous {flagged['ambiguous']}")


if __name__ == "__main__":
    main()
