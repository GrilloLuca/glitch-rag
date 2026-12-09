# Aggregate questions about effects

"Which effect do users like most?" or "which effect gets the most bug reports?" cannot be
answered by retrieval: a search returns the 5–8 reviews closest to the question, while
the answer needs every review that names an effect. These questions are answered from a
table built once, offline, by classifying those reviews; the RAG keeps answering point
questions.

## Pipeline

1. **Find the mentions.** [`config/effects.toml`](../config/effects.toml) lists the 26
   effects with the words users write for them. Aliases match whole words, ignoring case;
   a space or hyphen matches any run of them or none ("pixel sort", "pixel-sort",
   "pixelsort"); when two aliases overlap the longer wins ("pixel sort" is PIXELSORT, not
   PIXEL). Left out on purpose: "video" alone (the app's video mode, replaced by "video
   effect"), "sort" ("some sort of"), "win" ("pay to win") and the GLITCH effect (see
   below). `scripts/effect_mentions.py` counts them.
2. **Classify each review-effect pair.** `scripts/classify_effects.py` asks the model, for
   every effect a review names: is the review really about that effect, the sentiment
   towards the effect (not the app), whether it reports a bug, whether it asks for a
   change. Strict JSON schema; the code checks that the answer covers exactly the effects
   asked about. Output: `data/effect_mentions.jsonl`, ids and labels only.
3. **Report.** `app/effect_report.py` builds the figures an agent tool returns: counts and
   shares per effect with a 95% Wilson range, only for effects with at least 10 mentions;
   the others are listed by name as "too few mentions".

## Data

11,692 reviews; 399 name at least one effect, for 443 review-effect pairs. Classifying
them with `gemini-3.5-flash-lite` (reasoning effort low, 8 requests in parallel) takes
29 seconds.

## Checking the classifier against hand labels

30 pairs drawn by `scripts/effect_label_sheet.py`, stratified on the model's labels (6
"not about the effect", 8 positive, 8 negative, 4 mixed, 4 neutral) and labelled by hand
without seeing the model's answer. `scripts/effect_label_check.py` compares them; sentiment
and bug are compared where both say the pair is about the effect.

| Field | Prompt v1 | Prompt v2 |
|---|---|---|
| about the effect | 27/30 | 28/30 |
| bug report | 20/22 | 23/23 |
| sentiment | 13/22 | 16/23 |
| feature request | – | 22/23 |

**v1 → v2.** 8 of the 9 sentiment disagreements in v1 were feature requests ("the 3d
effect's strength should be adjustable"), and the hand labels were as inconsistent about
them as the model. v2 states the rule: only an explicit judgment on the effect counts; a
request alone is neutral; "nice, but I'd like X" is positive; "not good, it should X" is
negative; a request is never a bug, a behaviour different from what the app shows is. It
also adds a `feature_request` field: requests are 8 of the 22 relevant pairs in the
sample.

**What is left.** Of the 7 sentiment disagreements in v2, 4 follow the written rule better
than the hand label (praise of the app, not of the effect; praise and criticism together).
The other 3 are criticism phrased as a request ("it should be less sensitive"), which the
model reads as neutral. When the model says positive it was right 7 times out of 7, while
it missed 2 hand positives, so positive counts are a lower bound. "About the effect"
fails on generic words ("ruin the pixels").

**Caveat.** The v2 rule was written looking at these same 30 pairs, so v2's scores are
optimistic. A fresh sample is the honest check, before quoting these numbers.

## Results (prompt v2)

| Effect | Mentions | Positive | Positive share (95% range) | Bug reports | Feature requests |
|---|---:|---:|---|---:|---:|
| VHS | 104 | 41 | 39% (31–49%) | 33 | 36 |
| ANAGLYPH (3d) | 92 | 55 | 60% (50–69%) | 15 | 20 |
| GIF (animation) | 41 | 7 | 17% (9–31%) | 23 | 9 |
| PIXELSORT | 30 | 9 | 30% (17–48%) | 10 | 7 |
| GHOST | 25 | 3 | 12% (4–30%) | 3 | 8 |
| DATAMOSH | 23 | 4 | 17% (7–37%) | 7 | 8 |
| PAINT | 10 | 2 | 20% (6–51%) | 2 | 4 |
| WARP | 10 | 3 | 30% (11–60%) | 2 | 3 |

17 effects have 1–9 mentions; DEEPFRIED has none.

- **Most liked:** ANAGLYPH, with the most positive reviews (55) and the highest positive
  share (60%, 50–69%); next is VHS at 39% (31–49%).
- **GLITCH was dropped.** A first version of this table had GLITCH as the most liked
  effect (74% of 34). Reading those 34 reviews showed that "glitch effect(s)" is how users
  name all the app's effects ("best app for glitch effects"): at most 3 could mean the
  GLITCH effect itself, yet the classifier marked 33 as about it. The hand-labelled sample
  held only 2 GLITCH pairs, one of them a disagreement on exactly this point. Lesson:
  before quoting a top result, read the reviews behind it.
- **Most bug reports:** VHS in number (33), GIF in share (23 of 41).
- **Most feature requests:** VHS (36), then ANAGLYPH (20).
- Most effects get more criticism than praise: a review tends to name an effect when it
  breaks or disappoints. A hypothesis that negatives were mostly complaints about effects
  becoming paid did not hold: none of the 30 hand-labelled pairs was one.
