import json

import pytest

from app.effect_analysis import EffectOpinion
from app.effect_report import effects_report, load_opinions, share_range
from app.effects import Effect

EFFECTS = [Effect("VHS", ("vhs",)), Effect("GHOST", ("ghost",)), Effect("XOR", ("xor",))]


def opinion(effect, about=True, sentiment="positive", bug=False, request=False):
    return EffectOpinion(
        effect=effect, about_effect=about, sentiment=sentiment, bug_report=bug, feature_request=request
    )


def test_share_range_is_wider_with_fewer_reviews():
    small = share_range(7, 10)
    large = share_range(70, 100)

    assert small[0] < large[0] < 0.7 < large[1] < small[1]
    assert share_range(0, 0) is None


def test_share_range_stays_within_zero_and_one():
    assert share_range(0, 5)[0] == 0.0
    assert share_range(5, 5)[1] == 1.0


def test_report_keeps_figures_only_above_the_threshold():
    opinions = [opinion("VHS")] * 3 + [opinion("VHS", sentiment="negative", bug=True)] + [opinion("GHOST")]

    report = effects_report(opinions, EFFECTS, min_mentions=4)

    assert [row["effect"] for row in report["effects"]] == ["VHS"]
    vhs = report["effects"][0]
    assert (vhs["mentions"], vhs["positive"], vhs["bug_reports"]) == (4, 3, 1)
    assert vhs["positive_share"]["percent"] == 75
    low, high = vhs["positive_share"]["range_95_percent"]
    assert low < 75 < high
    assert report["too_few_mentions"] == ["GHOST"]
    assert report["never_mentioned"] == ["XOR"]


def test_report_ignores_mentions_that_are_not_about_the_effect():
    opinions = [opinion("VHS")] * 2 + [opinion("VHS", about=False, sentiment="neutral")] * 5

    report = effects_report(opinions, EFFECTS, min_mentions=3)

    assert report["effects"] == []
    assert report["too_few_mentions"] == ["VHS"]
    assert report["mentions_about_an_effect"] == 2


def test_report_is_plain_json():
    report = effects_report([opinion("VHS")] * 10, EFFECTS)

    assert json.loads(json.dumps(report)) == json.loads(json.dumps(report, sort_keys=True))


def test_load_opinions_reads_the_classifier_output(tmp_path):
    path = tmp_path / "effect_mentions.jsonl"
    row = {"review_id": "abc", "model": "m", **opinion("VHS", request=True).model_dump()}
    path.write_text(json.dumps(row) + "\n\n")

    assert load_opinions(path) == [opinion("VHS", request=True)]


@pytest.mark.parametrize("missing", ["feature_request", "sentiment"])
def test_load_opinions_fails_on_an_old_file(tmp_path, missing):
    row = {"review_id": "abc", **opinion("VHS").model_dump()}
    del row[missing]
    path = tmp_path / "effect_mentions.jsonl"
    path.write_text(json.dumps(row) + "\n")

    with pytest.raises(KeyError):
        load_opinions(path)


def test_report_ignores_effects_no_longer_in_the_list():
    # Rows classified before an effect was dropped from config/effects.toml.
    opinions = [opinion("VHS")] * 10 + [opinion("GLITCH")] * 30

    report = effects_report(opinions, EFFECTS)

    assert [row["effect"] for row in report["effects"]] == ["VHS"]
    assert report["mentions_about_an_effect"] == 10


def test_rankings_order_effects_by_each_share():
    opinions = (
        [opinion("VHS")] * 6 + [opinion("VHS", sentiment="negative", bug=True)] * 6
        + [opinion("GHOST")] * 9 + [opinion("GHOST", sentiment="negative")] * 1
    )

    rankings = effects_report(opinions, EFFECTS, min_mentions=5)["rankings"]

    assert rankings["by_positive_share"]["order"] == ["GHOST", "VHS"]
    assert rankings["by_negative_share"]["order"] == ["VHS", "GHOST"]
    assert rankings["by_bug_share"]["order"] == ["VHS", "GHOST"]
    assert rankings["by_mentions"]["order"] == ["VHS", "GHOST"]


def test_rankings_by_count_can_differ_from_rankings_by_share():
    # "Più segnalazioni di bug" asks for a count: 30 out of 100 beats 6 out of 10.
    opinions = (
        [opinion("VHS", bug=True)] * 30 + [opinion("VHS")] * 70
        + [opinion("GHOST", bug=True)] * 6 + [opinion("GHOST")] * 4
    )

    rankings = effects_report(opinions, EFFECTS, min_mentions=5)["rankings"]

    assert rankings["by_bug_share"]["order"] == ["GHOST", "VHS"]
    assert rankings["by_bug_reports"]["order"] == ["VHS", "GHOST"]


def test_a_leader_is_clear_only_when_the_ranges_do_not_overlap():
    close = [opinion("VHS")] * 7 + [opinion("VHS", sentiment="negative")] * 3 + [opinion("GHOST")] * 6 + [
        opinion("GHOST", sentiment="negative")
    ] * 4
    apart = [opinion("VHS")] * 95 + [opinion("VHS", sentiment="negative")] * 5 + [opinion("GHOST")] * 20 + [
        opinion("GHOST", sentiment="negative")
    ] * 80

    assert effects_report(close, EFFECTS, min_mentions=5)["rankings"]["by_positive_share"]["leader_is_clear"] is False
    assert effects_report(apart, EFFECTS, min_mentions=5)["rankings"]["by_positive_share"]["leader_is_clear"] is True


def test_rankings_with_one_effect_have_no_clear_leader():
    rankings = effects_report([opinion("VHS")] * 10, EFFECTS)["rankings"]

    assert rankings["by_positive_share"] == {"order": ["VHS"], "leader_is_clear": False}
