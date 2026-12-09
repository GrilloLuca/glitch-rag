from pathlib import Path

import pytest

from app.effects import Effect, EffectMatcher, load_effects

EFFECTS = [
    Effect("PIXEL", ("pixel",)),
    Effect("PIXELSORT", ("pixel sort", "sorting")),
    Effect("DATAMOSH", ("data mosh", "mosh")),
    Effect("GHOST", ("ghost",)),
    Effect("GLITCH", ("glitch effect", "glitch effects")),
]
matcher = EffectMatcher(EFFECTS)


@pytest.mark.parametrize(
    "text", ["Pixel Sort is great", "the pixel-sort crashes", "PIXELSORT!", "pixel  sort", "pixel - sort"]
)
def test_alias_matches_with_any_separator_and_case(text):
    assert matcher.mentions(text) == ["PIXELSORT"]


def test_aliases_match_whole_words_only():
    assert matcher.mentions("some sort of ghostly look, moshpit vibes") == []


def test_the_longer_overlapping_alias_wins():
    assert matcher.mentions("pixel sort works") == ["PIXELSORT"]
    assert matcher.mentions("pixel art works") == ["PIXEL"]
    assert matcher.mentions("pixel sort and pixel are both great") == ["PIXELSORT", "PIXEL"]


def test_mentions_follow_the_text_order_and_appear_once():
    text = "Ghost is nice, data mosh crashes, ghost again, datamosh again"

    assert matcher.mentions(text) == ["GHOST", "DATAMOSH"]


def test_multi_word_alias_does_not_match_its_first_word_alone():
    assert matcher.mentions("I glitch my photos") == []
    assert matcher.mentions("the glitch effects are amazing") == ["GLITCH"]


def test_word_boundaries_work_beyond_ascii():
    assert matcher.mentions("эффект ghost лучший") == ["GHOST"]
    assert matcher.mentions("ghostеффект") == []


def test_load_effects_reads_the_table(tmp_path):
    path = tmp_path / "effects.toml"
    path.write_text('[effects]\nVHS = ["vhs"]\nDATAMOSH = ["data mosh", "mosh"]\n')

    assert load_effects(path) == [Effect("VHS", ("vhs",)), Effect("DATAMOSH", ("data mosh", "mosh"))]


@pytest.mark.parametrize(
    "content",
    [
        "",
        "[effects]\n",
        '[effects]\nVHS = []\n',
        '[effects]\nVHS = "vhs"\n',
        '[effects]\nVHS = ["vhs"]\nTAPE = ["VHS"]\n',
        '[effects]\nA = ["pixel sort"]\nB = ["pixel-sort"]\n',
    ],
)
def test_load_effects_rejects_bad_files(tmp_path, content):
    path = tmp_path / "effects.toml"
    path.write_text(content)

    with pytest.raises(ValueError):
        load_effects(path)


def test_the_project_effects_file_loads():
    effects = load_effects(Path("config/effects.toml"))

    assert len(effects) == 26
    assert "win" not in {alias for effect in effects for alias in effect.aliases}
    assert "GLITCH" not in {effect.name for effect in effects}  # a generic term, see the file
