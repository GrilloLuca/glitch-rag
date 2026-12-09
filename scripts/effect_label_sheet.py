"""Draws review-effect pairs from data/effect_mentions.jsonl for labelling by hand.

Writes data/effect_labels_sheet.md (review texts, so it stays in data/) without the
model's labels, so they cannot sway the person labelling, and data/effect_labels_sample.jsonl
with the pairs drawn. The draw is stratified on the model's labels, so every class is
represented: agreement is then measured per class, not as one overall accuracy.

    uv run python -m scripts.effect_label_sheet
"""

import json
import random
from pathlib import Path

from app.config import get_settings
from app.effects import load_effects

MENTIONS = Path("data/effect_mentions.jsonl")
SHEET = Path("data/effect_labels_sheet.md")
SAMPLE = Path("data/effect_labels_sample.jsonl")
SEED = 8
# How many pairs to draw for each label the model gave.
QUOTAS = {"not about": 6, "positive": 8, "negative": 8, "mixed": 4, "neutral": 4}

INSTRUCTIONS = """\
# Etichette per effetto: {n} coppie recensione-effetto

Per ogni coppia completa la riga **Etichetta** sotto la recensione, senza cambiare il codice
all'inizio della riga:

- `about`: `si` se la recensione parla davvero di quell'effetto dell'app, `no` se la parola ha
  un altro significato.
- `sentiment`: l'opinione sull'**effetto**, non sull'app: `pos`, `neg`, `mix` (elogi e
  critiche), `neu` (citato senza giudizio).
- `bug`: `si` solo se descrive un malfunzionamento di quell'effetto.
- `richiesta`: `si` se chiede di cambiare o aggiungere qualcosa all'effetto, altrimenti `no`.

Con `about=no` non c'è un'opinione sull'effetto da giudicare: scrivi solo `about=no` e lascia
vuoto il resto.

Esempi: `Etichetta P01: about=si sentiment=neg bug=no richiesta=si` · `Etichetta P02: about=no`
"""


def label_of(row: dict) -> str:
    return "not about" if not row["about_effect"] else row["sentiment"]


def main() -> None:
    settings = get_settings()
    aliases = {e.name: ", ".join(e.aliases) for e in load_effects(settings.effects_file)}
    with (settings.index_dir / "reviews.jsonl").open(encoding="utf-8") as file:
        texts = {r["id"]: r["text"] for r in map(json.loads, file)}
    with MENTIONS.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]

    rng = random.Random(SEED)
    drawn: list[dict] = []
    for label, quota in QUOTAS.items():
        pool = [row for row in rows if label_of(row) == label]
        drawn += rng.sample(pool, min(quota, len(pool)))
    rng.shuffle(drawn)

    parts = [INSTRUCTIONS.format(n=len(drawn))]
    with SAMPLE.open("w", encoding="utf-8") as sample:
        for i, row in enumerate(drawn, start=1):
            code = f"P{i:02d}"
            sample.write(json.dumps({"code": code, "review_id": row["review_id"], "effect": row["effect"]}) + "\n")
            text = texts[row["review_id"]].replace("\n", " ")
            parts.append(
                f"## {code} · {row['effect']} (parole cercate: {aliases[row['effect']]})\n\n"
                f"> {text}\n\nEtichetta {code}: about= sentiment= bug= richiesta=\n"
            )
    SHEET.write_text("\n".join(parts), encoding="utf-8")
    print(f"{len(drawn)} pairs -> {SHEET} (to fill in) and {SAMPLE}")


if __name__ == "__main__":
    main()
