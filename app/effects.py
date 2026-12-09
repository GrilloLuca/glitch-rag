"""The app's effects and the words users write for them, found in review texts."""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Effect:
    name: str
    aliases: tuple[str, ...]


def load_effects(path: Path) -> list[Effect]:
    """Reads the [effects] table: effect name -> list of aliases."""
    with path.open("rb") as file:
        table = tomllib.load(file).get("effects")
    if not isinstance(table, dict) or not table:
        raise ValueError(f"{path}: missing or empty [effects] table")

    effects: list[Effect] = []
    owner: dict[str, str] = {}
    for name, aliases in table.items():
        if not isinstance(aliases, list) or not aliases or not all(
            isinstance(alias, str) and alias.strip() for alias in aliases
        ):
            raise ValueError(f"{path}: {name} needs a non-empty list of aliases")
        for alias in aliases:
            key = normalize_alias(alias)
            if key in owner:
                raise ValueError(f"{path}: alias {alias!r} is used by {owner[key]} and {name}")
            owner[key] = name
        effects.append(Effect(name, tuple(aliases)))
    return effects


def normalize_alias(alias: str) -> str:
    """'Pixel-Sort' and 'pixel sort' are the same alias."""
    return " ".join(re.split(r"[\s-]+", alias.strip().lower()))


def alias_pattern(alias: str) -> str:
    """Whole-word regex for an alias; a space or hyphen matches any run of them, or none."""
    words = normalize_alias(alias).split(" ")
    body = r"[\s-]*".join(re.escape(word) for word in words)
    return rf"(?<!\w){body}(?!\w)"


class EffectMatcher:
    def __init__(self, effects: list[Effect]) -> None:
        self._patterns = [
            (effect.name, re.compile(alias_pattern(alias), re.IGNORECASE))
            for effect in effects
            for alias in effect.aliases
        ]

    def mentions(self, text: str) -> list[str]:
        """Effects mentioned in `text`, in order of first appearance, each once.

        A match that lies inside a longer match of another effect does not count:
        in "pixel sort" only PIXELSORT is mentioned, not PIXEL as well.
        """
        spans = [
            (match.start(), match.end(), name)
            for name, pattern in self._patterns
            for match in pattern.finditer(text)
        ]
        kept = [
            (start, end, name)
            for start, end, name in spans
            if not any(
                other != name and o_start <= start and end <= o_end and o_end - o_start > end - start
                for o_start, o_end, other in spans
            )
        ]
        return list(dict.fromkeys(name for _, _, name in sorted(kept)))
