# RAG over reviews – first evaluation (2026-11-04)

`POST /ask` answers a question from the reviews: semantic search retrieves the top 5
reviews, the model answers **only** from them and cites each claim by review id, and the
API checks every cited id against the retrieved reviews (`app/rag.py`).

- **Retrieval**: semantic search, `bge-m3`, k = 5, 11,409 searchable reviews.
- **Generation**: `qwen2.5:7b`, local on Ollama, `temperature=0.2`.
- **Response**: answer, verified `citations`, `invalid_citation_ids` (cited but not
  retrieved), `retrieved_ids` (what the model was given).

## Before and after: "Come esporto un video in HD con Glitch!?"

| | Day 3, no retrieval (`/chat`) | Day 8, RAG (`/ask`) |
|---|---|---|
| Answer | Seven confident steps through menus that do not exist ("Settings → Export → HD", "File → Export → HD") | "The reviews do not explain how to export a video in HD; some users report export problems" |
| Sources | None | 5 retrieved reviews, the claim checkable against them |
| Correct? | No: invented | Yes: it says what the sources do and do not contain |

Same model. The difference comes from the sources and the rules in the prompt.

## Six questions

Retrieval and generation are judged separately, using `retrieved_ids` to read what the
model was given.

| Question | Retrieval | Generation | Faithful? |
|---|---|---|---|
| Export in HD | Partial: where videos are saved, importing, one export problem | Honest "not in the reviews"; the claim about export problems is not cited although a retrieved review supports it | Yes, one uncited claim |
| Problems with datamosh | Good: 5/5 relevant | Uses 3 of 5 (drops "hard to use" and "broken") | Yes |
| What users think of ads | Good: 5/5 complaints, in 4 languages | Cites 1 of 5 and says "some users" when all five complain; does not mention they are from 2015–2017 | Yes, incomplete |
| App freezes when saving a video | Good: 5/5 about saving videos | Merges two reviews into a claim neither makes (freezing *while editing* after premium + videos *not saved*); ignores two relevant reviews | Partly |
| How to change my password | No relevant review (expected) | "No reviews cover this" | Yes |
| Version 4.1.13 | Unrelated reviews about the UI, 2014–2017 | "The reviews do not cover version 4.1.13" | Yes, but 10 reviews of that version exist |

Totals: 0 invented citation ids; 3/3 unanswerable questions correctly declined;
on the 3 questions with good retrieval, the answer uses on average 2 of 5 relevant reviews.

## Findings

- **Hallucination is solved, incomplete synthesis is the new problem.** The model no longer
  invents facts or sources, but it uses only part of what it is given, and once merged two
  sources into an unsupported claim. Retrieval is currently better than generation.
- **Answers list reviews instead of grouping them by theme** ("a user in 2019…, a user in
  2025…") rather than "users report three kinds of problems".
- **Answers vary between runs**: the datamosh answer cited 5 reviews in one run and 3 in the
  next, with the same retrieved reviews, because of `temperature=0.2`. Evaluation runs need
  `temperature=0`.
- **Version questions need a metadata filter**: `app_version` is in the index but search only
  looks at the text.
- **Aggregate questions are out of scope for RAG.** "Which effect had the most bug reports?"
  retrieves generic bug complaints and the model correctly declines. Answering it needs
  classification of every relevant review plus counting, exposed later as a tool for an
  agent (week 5).

## Next experiments

One change at a time, measured on these six questions:

1. `temperature=0` for answers in evaluation runs.
2. Prompt: "use every relevant review and group the information by theme".
3. Metadata filter on `app_version` and on date for recent questions.
4. Keyword and hybrid retrieval on the same questions (`"mode"` in the request).

---

# Run 2 – Documentation as a second source (2026-11-05)

The knowledge base in `knowledge/` (FAQ, effects, store description) is split by heading
into 44 chunks (`app/chunking.py`), embedded with the section path, and searched next to
the reviews. The prompt separates `<documentation>` (official: how the app works) from
`<reviews>` (user experiences) and asks to state disagreements between them.

- **Retrieval**: semantic, top 3 documentation chunks + top 5 reviews.
- **Generation**: `qwen2.5:7b`, `temperature=0` (Run 1 used 0.2: a second variable changed).

## The six questions of Run 1

| Question | Run 1 (reviews only) | Run 2 (+ documentation) | |
|---|---|---|---|
| Export in HD | "Not in the reviews" | Correct answer from the FAQ, 4/4 claims faithful; omits that both tools are premium | Much better |
| Problems with datamosh | 3 of 5 reviews used | 5 of 5, grouped by kind of problem; does not say the documentation confirms it is premium | Better |
| What users think of ads | 1 of 5 reviews used | 3 of 5, but reads "ads are annoying" as positive and concludes users are "divided" when all five complain | Not faithful |
| App freezes when saving a video | Two reviews merged into one claim | Three reviews merged into a claim only one of them makes | Not faithful |
| How to change my password | Declined | Declined, suggests contacting support | Same |
| Version 4.1.13 | Declined | Declined | Same |

## Four questions for the documentation

| Question | Top documentation chunk | Answer | Faithful? |
|---|---|---|---|
| Where are videos saved? | FAQ "Where are my photos and videos saved?" (1st) | `Movies/ImageGlitcher`, also in the gallery | Yes |
| What does premium include? | FAQ "What does the premium version include?" (1st) | All premium effects and higher photo resolutions; omits the list of premium effects and the plans | Yes, incomplete |
| Is Datamosh free? | Effects "Datamosh: Access: Premium" (1st) | "No, it requires premium" (2 documentation chunks) and "some users asked for it to be free" (4 reviews) | Yes: the best answer of the run |
| Which formats can I export? | FAQ on HD export (1st), FAQ on formats (2nd) | JPG for photos; MP4, GIF "or Datamosh" for videos: Datamosh is an effect, not a format | No, one error |

## Totals

| | Run 1 (6 questions) | Run 2 (10 questions) |
|---|---:|---:|
| Fabricated citation ids | 0 | 0 |
| Unanswerable questions correctly declined | 3/3 | 2/2 |
| Answers fully faithful | 3/6 (export, password, version) | 7/10 |
| Right documentation chunk ranked 1st or 2nd | – | 5/5 |

## Findings

- **Documentation solves "how do I" questions**: export, save location, premium, formats.
  The right chunk was ranked 1st in 4 of 5 cases and 2nd in the other.
- **Documentation and reviews combine well when the question asks for both.** "Is Datamosh
  free?" cites the official answer and the user requests separately. When the question
  only asks about users ("what problems do users report"), the model ignores the
  documentation, even when it confirms the reviews.
- **Faithfulness errors are about what sources say, not what they are about.** Retrieval
  finds the right topic; the model then misreads polarity ("annoying"), merges different
  complaints into one claim, or mixes up concepts (an effect listed as a format).
- **Answers are faithful but incomplete**: key facts in the cited chunk are left out
  (the premium requirement for HD video, the list of premium effects).
- **Documentation retrieval always returns 3 chunks**, even when no chunk is relevant
  (ads, password): three slots of irrelevant context.

## Next experiments

1. Prompt rule: "each sentence describes only what the sources cited in it say".
2. A golden set of expected facts per question, to measure completeness (week 3).
3. A similarity threshold, calibrated on this index, to drop documentation chunks below the
   noise level.

---

# Run 3 – Automated end-to-end evaluation (2026-11-18)

The manual evaluation of Run 2 is now a command. `evals/rag_questions.jsonl` holds the
10 questions with their category, the documentation chunks that should be retrieved and
the facts the answer must contain. `scripts/eval_rag.py` runs every question through the
same `answer_question` used by `/ask` (no HTTP server), scores it with the pure function
`score_answer` (`app/rag_eval.py`) and saves question, full response, score and latency
to `data/runs/rag_<run>_<model>.jsonl`.

```bash
uv run python -m scripts.eval_rag evals/rag_questions.jsonl week2
```

- **Retrieval**: semantic, top 3 documentation chunks + top 5 reviews (as in Run 2).
- **Generation**: `qwen2.5:7b`, `temperature=0`, local on Ollama, CPU only (Intel Mac).

## Metrics

| Metric | What it checks |
|---|---|
| Doc hit@3 | An expected documentation chunk is among the 3 retrieved (how-to questions) |
| Cites expected doc | The answer cites that chunk |
| Answered with citations | Answerable questions cite at least one source |
| Correct declines | Unanswerable questions cite nothing |
| Facts included | Expected facts found in the answer: each fact is a list of alternatives, case-insensitive substring match |
| Invented citations | Cited ids that were not retrieved |

A metric that does not apply to a question (doc hit for an opinion question, decline for
an answerable one) is `None` and is left out of the totals.

## Baseline: week 2

| Metric | Result |
|---|---:|
| Doc hit@3 | 5/5 (100%) |
| Cites expected doc | 5/5 (100%) |
| Answered with citations | 8/8 (100%) |
| Correct declines | 2/2 (100%) |
| Facts included | 13/16 (81%) |
| Invented citations | 0 |
| Errors | 0 |
| Seconds per question | 59.2 on average; 52.7 without the first question (117.6 s, model loading) |

The three missing facts are all real omissions:

- **Export in HD**: no mention that Datamosh and Video are premium (seen by hand in Run 2).
- **Premium content**: no premium effect named.
- **App freezes when saving**: the answer cites three reviews (a freeze while *editing*,
  videos *not saved*, videos *saved with errors*), merges them into "yes, it is a known
  problem" and keeps only the one that is not about saving.

Answers are identical word for word across three runs at `temperature=0`; only latency
changes. Retrieval and citation numbers match the manual Run 2.

## What the automatic metrics cannot see

Keyword facts measure **presence, not correctness**. Two answers pass every automatic
check and are still not faithful:

- **Ads**: "users are divided" when every retrieved review complains, yet the fact
  "annoying" is found.
- **Formats**: "MP4, GIF or Datamosh" lists an effect as a format, yet JPG, MP4 and GIF
  are all found.

Manual faithfulness is unchanged from Run 2: 7/10. Automating it (a second model as a
judge, checked against these manual labels) is the next step.

## Lessons on writing expected facts

The first two versions of the facts scored 10/14 and 11/13 on the same answers: the
differences were measurement errors, not model changes.

- **No alternative may appear in the question.** "video" in the facts for "How do I
  export a video in HD?" is always found, so the fact measures nothing.
- **Use stems, not words.** "risoluzione" does not match "risoluzioni"; "risoluz" matches
  both.
- **Match the answer's language, or use language-independent terms.** English keywords
  ("effects") against Italian answers ("effetti") fail on correct answers. Numbers, file
  formats, paths and effect names work in every language.
- **An alternative counts as much as the others.** `["animation", "datamosh", "premium"]`
  is satisfied by the word "Datamosh" alone, so the premium omission disappears from the
  numbers. A fact that must be checked has to stand alone.

## Next experiments

1. LLM-as-a-judge faithfulness, validated against the manual labels of Runs 2 and 3.
2. A larger question set (week 3), with more opinion questions.
3. Prompt rule: "each sentence describes only what the sources cited in it say",
   measured with this command.

---

# Run 4 – Week 3 baseline: 23 questions, rebuilt indexes, a second model (2026-11-19)

## Rebuilt indexes

Every index now records the embedding model, row count and dimensions in
`index_meta.json`, written last by the build scripts. `ReviewSearch.load` refuses an
index built with another model, or whose files do not match, and the API does not start
on it (`app/index_meta.py`).

Both indexes were rebuilt with a freshly downloaded `bge-m3`. On the 10 questions of
Run 3 the 10 answers and the 10 lists of retrieved ids are identical to the week 2 run:
the rebuild changed nothing.

## The question set grows to 23

| Category | Run 3 | Run 4 |
|---|---:|---:|
| `howto` | 5 | 12 |
| `opinion` | 3 | 6 |
| `unanswerable` | 2 | 5 |

New how-to questions cover subscriptions, purchases, photo resolution, prices, cloud
files and an effect's video support. Opinion facts were written from the retrieved
reviews, not from the model's answers. One fact of Run 3 broke the rule on question
words ("salv" in "quando salvo") and was replaced by the two real complaints, saving
errors and freezes while editing. Two questions have no keyword facts because the right
answer cannot be checked by keywords: "no" for "does Hacker work on video?", and "the
reviews praise the effects in general, without naming one".

`scripts/rescore_rag.py` re-scores a saved run against an edited question file in
seconds, without calling the model.

## Baseline: week 3 (`qwen2.5:7b`, 23 questions)

| Metric | Result |
|---|---:|
| Doc hit@3 | 12/12 |
| Cites expected doc | 12/12 |
| Answered with citations | 18/18 |
| Correct declines | 5/5 |
| Facts included | 23/27 (85%) |
| Invented citations | 0 |
| Seconds per question | 49.7 |
| Faithful answers (by hand) | 15/23; 2 partly, 6 not (relabelled in Run 5: 12/8/3) |

Retrieval found the right documentation chunk for all 12 how-to questions, and the 3
new unanswerable questions (app language, active users, web version) were declined.

## Unfaithful answers that pass every automatic check

- **Praised effects**: "reviews mainly praise Zalgo and Chromatic". The two cited
  reviews say "I really like the effects" and "Effects are abundant": the effect names
  are invented, and the citations are valid ids. **Citation verification checks that a
  source was retrieved, not that it says what the sentence claims.**
- **Photo resolution**: "with the free plan the highest resolution is HIGH". The FAQ
  says free users get LOW only. Facts 2/2.
- **Subscription price**: "the price is the same for the monthly and the yearly plan".
  The FAQ says both plans unlock the same features. This one is caught: the fact
  "country" is missing.
- Minor: "sometimes crashes" became "often crashes" (VHS); "the app is generally
  stable" from two reviews (stability, an aggregate question in disguise).

## `qwen3:8b` on the 10 questions of Run 3

`qwen3:8b` with thinking turned off (`LLM_REASONING_EFFORT=none`). With thinking on,
it generated several hundred reasoning tokens per question at about 1.8 tokens/s, and
half of the questions timed out at 180 s.

| | `qwen2.5:7b` | `qwen3:8b` |
|---|---:|---:|
| Doc hit@3 | 5/5 | 5/5 |
| Facts included (current facts) | 14/17 (82%) | 16/17 (94%) |
| Correct declines (metric) | 2/2 | 0/2 |
| Faithful answers (by hand) | 7/10 | 7/10 |
| Seconds per question | 59 | 86 |

Same number of faithful answers, different errors. `qwen3:8b` fixes two errors of the
7B (ads read as "divided", Datamosh listed as a format) and lists all premium effects,
but states an absence as a fact ("changing the password is not available in the app",
citing an unrelated chunk) and cites five reviews to say that no review covers version
4.1.13. That answer is a correct decline: the metric "decline = no citations" held for
the 7B and breaks for a model that cites more. `qwen2.5:7b` stays the reference model.

## Findings

- **Keyword metrics now overstate quality.** Facts 85%, citations valid, retrieval
  100%, but 6 of 23 answers are unfaithful. The gap is in what the answer claims about
  its sources, which no keyword check can see.
- **A metric tuned on one model can break on another**: the decline proxy.
- **Questions that ask for a ranking get a ranking**, even from sources that cannot
  support one ("mainly Zalgo and Chromatic"). Aggregate questions stay for the agent in
  week 5.

## Next

1. An LLM judge that checks each claim against the cited sources and recognises a
   decline from its content, validated against the manual labels of Runs 3 and 4.
2. Then the prompt rule "each sentence says only what its cited sources say", measured
   with the judge.

# Run 5 – Looking for an automatic faithfulness judge (2026-11-28)

Run 4 showed answers that pass every keyword check and still claim things their sources
do not say. This run looks for a judge that finds them automatically, and validates every
candidate against manual labels of the 23 answers of the week 3 baseline
(`evals/faithfulness_labels.jsonl`).

## Manual labels, revised

One label per answer:

- **faithful**: every claim is stated by a cited source. Omissions are allowed.
- **partial**: the main message is right, but at least one detail is not in the sources.
- **unfaithful**: the main message is not in the sources, or contradicts them.

With these definitions the week 3 baseline has 12 faithful, 8 partial and 3 unfaithful
answers. Run 4 counted 15 faithful, 2 partly and 6 not, with less precise definitions.

## Metrics

Each judge's verdict is compared with the label:

- **same verdict**: out of 23;
- **problems found**: of the 11 answers labelled partial or unfaithful, how many the judge
  does not call faithful. Missing a problem is the costly error;
- **false alarms**: of the 12 faithful answers, how many the judge does not call
  faithful. A false alarm costs a manual check.

## How the judge works

`app/judge.py`. A judge model splits the answer into claims. For each claim, in this
order, it says whether the claim is about missing information, copies word for word the
sentence of a cited source that supports it (the evidence), then gives a verdict:
supported, unsupported or contradicted. The JSON schema fixes the order: with structured
output the model writes the fields in schema order, so the evidence comes before the
verdict.

The rest is code:

- the answer's verdict: no bad claim → faithful; a contradicted claim, or more than half
  bad → unfaithful; otherwise partial;
- a "supported" claim whose evidence is not in the cited source becomes unsupported. The
  comparison ignores case, markdown and quotes, and accepts evidence quoted in pieces
  (lines, or parts joined by "...");
- claims that are only citation markers are dropped;
- review sources carry their month and star rating, for claims such as "recent and old
  reviews".

## Results

| Judge | Same verdict | Problems found | False alarms |
|---|---:|---:|---:|
| `qwen3:8b`, verdict before evidence | 15/23 | 5/11 | 0/12 |
| `qwen3:8b`, evidence first, quote check | 14/23 | 5/11 | 3/12 |
| + markers dropped, quotes in pieces | 14/23 | 4/11 | 2/12 |
| Bespoke-MiniCheck on `qwen3:8b`'s claims, in Italian | 10/23 | 8/11 | 6/12 |
| + claims translated into English by `qwen2.5:7b` | 11/23 | 8/11 | 5/12 |
| + answers split into sentences in code instead of by `qwen3:8b` | 12/23 | 9/11 | 5/12 |

`qwen3:8b` runs with thinking off. The first version wrote its verdict before quoting
the source, so its verdicts could not be checked against the sources; from the second
version on, every "supported" claim comes with a quote that code can find. The month
and star rating of reviews were added after these runs and are measured only in the
reasoning experiment below.

Bespoke-MiniCheck is a 7B model trained for one task: given a document and a claim,
answer whether the document supports the claim. It checks claims; it does not extract
them. The last MiniCheck run took about 9 minutes for the 23 answers, against about 42
for the same check on `qwen3:8b`'s claims, without counting the extraction itself: each
model is now loaded once, and `qwen3:8b` is not needed.

The translator is the same model that wrote the answers. It translates, it does not
judge, but it could smooth an error away: on the two error-carrying claims checked by
hand ("Subscriptions menu", "HIGH"), the translation kept the error.

## What the judges get wrong

- **`qwen3:8b` finds the right sentence and still says "supported".** "Use Restore
  Purchases in the Subscriptions menu" against "use Restore Purchases on the Premium
  screen"; "free users get HIGH" against "HIGH requires premium". Putting the evidence
  first did not fix this: finding the evidence and comparing its details are different
  skills.
- **MiniCheck finds most errors, but is strict.** It flags an omitted step, a dropped
  condition and "album app" for "gallery app". With Italian claims and English sources
  it rejected near-literal translations; translating the claims removed part of these
  false alarms. It misses "same features" read as "same price".
- **A claim without a cited source is unsupported, by rule.** This catches "it is not
  possible to change the language", which no source says, and also flags one sentence of
  a correct decline.
- **Extracting claims with an LLM adds noise**: duplicated claims, fragments without a
  subject, sentences copied from the sources instead of the answer. Splitting the answer
  into sentences in code was faster and at least as good.
- **One error is invisible to any claim-by-claim judge.** Asked whether the app freezes
  when saving, the answer says "yes, it is a known problem" and cites a review about
  freezes while editing. Each claim is true; the answer is to another question. That is
  relevance to the question, not faithfulness to the sources.

## Thinking on: model or reasoning?

`qwen3:8b` with thinking on, on 6 answers: the 4 with errors that the judge missed with
thinking off, and 2 faithful answers with many claims, to watch for false alarms.

| | Thinking off | Thinking on |
|---|---:|---:|
| Problems found | 0/4 | 2/4 |
| False alarms | 0/2 | 0/2 |

With thinking on, each answer takes about 5 minutes. Only one error is caught for the right reason: "same price" against "same features",
the one MiniCheck misses. The photo resolution answer is flagged for a smaller error
("FULL, about 8 megapixels"; 8 megapixels is HIGH) while "free users get HIGH" still
passes, with the right sentence quoted as evidence. With thinking on, the judge also
lists sentences of the sources as claims of the answer. The limit is mostly the model,
not the missing reasoning.

## Findings

- **No local judge is reliable on a laptop CPU.** The best catch rate is MiniCheck, 9/11
  with 5/12 false alarms; the fewest false alarms come from `qwen3:8b`, 2/12, with only
  4/11 problems found.
- **Agreement hides what matters.** 14/23 same verdicts sounds acceptable until the
  confusion matrix shows that 7 of 11 problems pass.
- **Two verifiers fail on different answers.** MiniCheck misses "same price"; `qwen3:8b`
  with thinking catches it and misses the details MiniCheck catches.
- **Keep in code what code can decide**: the quote check, the rule for claims without a
  source, sentence splitting and the answer's verdict.

## Next

1. Week 4: the same 23 labels with a Foundry model as judge. In production the judge is
   usually a stronger model than the generator.
2. The prompt rule "each sentence says only what its cited sources say", measured by
   hand and with the judge.

# Run 6 – A prompt rule for faithfulness (2026-12-01)

Three rules were added to the RAG prompt, one for each kind of error in the week 3
baseline:

1. Each sentence says only what its cited sources say: names, numbers, plans, menus and
   screens as written in the sources, no changed quantities or frequencies, no steps or
   advice the sources do not contain.
2. When the sources do not cover something, say so; do not conclude that it does not
   exist or is not possible.
3. Each review is one user's experience: report what the cited reviews say, without
   extending it to all users and without rankings the sources do not make.

The rules carry no examples taken from the 23 answers: examples from the test set
would teach the prompt the test and inflate the result.

The first run answered one question in Chinese, the language of some of its sources.
The second run moved the language rule from the end of the list to the top and made
it explicit: "always answer in the language of the question, even when the sources are
in other languages". The second prompt is the one kept.

| | Baseline | + faithfulness rules | + language rule first |
|---|---:|---:|---:|
| Faithful | 12 | 17 | **14** |
| Partly faithful | 8 | 5 | 7 |
| Unfaithful | 3 | 1 | 2 |
| Facts included | 23/27 | 18/27 | 21/27 |
| Cites expected doc | 12/12 | 10/12 | 11/12 |
| Answered with citations | 18/18 | 16/18 | 17/18 |
| Answers in another language | 0 | 1 | 0 |
| Correct declines | 5/5 | 5/5 | 5/5 |
| Seconds per question | 50 | 60 | 68 |

Faithfulness labels use the definitions of Run 5. For these two runs they were drafted
with an AI assistant and accepted without a second review by hand.

## What changed

- **Fixed in both runs**: Datamosh listed as a video format; "it is not possible to
  change the language", now "the sources do not cover it"; free users' "HIGH"
  resolution, though the first run drops the citation; "contact support" in the restore
  steps, though the second run adds another uncited step.
- **Fixed in one run only**: invented effect names ("mainly Zalgo and Chromatic") are
  gone with the rules and come back when the language rule moves.
- **Never fixed**: "Restore Purchases in the Subscriptions screen" (the source says the
  Premium screen), "often crashes" (the review says sometimes), and freezes while
  saving attributed to a review about freezes while editing.
- **New errors**: the 1280-pixel limit of Datamosh applied to every video; a lag
  attributed to the review that says "no problems"; a claim about the documentation
  with no documentation cited.

## Findings

- **Any change to the prompt reshuffles the answers.** Moving one rule changed 15 of
  23 answers. With a 7B model at temperature 0, a difference of 2–3 answers out of 23
  is the size of the change that a moved line produces.
- **The direction holds, the size is uncertain.** Both prompts with the rules beat the
  baseline: 14 and 17 faithful answers against 12, 2 and 1 unfaithful against 3. One
  run on 23 questions cannot say by how much.
- **Stricter rules cost completeness.** Answers get shorter and more cautious: fewer
  expected facts, one answerable question declined, two answers without citations in
  the first run.
- **Longer prompts, slower answers.** Seconds per question grew from 50 to 68, with a
  longer prompt and longer answers; the state of the laptop during each run also
  counts.
- **Retrieval is not perfectly repeatable.** Two of 23 questions retrieved a slightly
  different list (one chunk swapped, two reviews in reverse order): near ties in the
  query embeddings computed on CPU.
- **Generation varies between Ollama sessions** (found on 2026-12-02). With the same
  prompt, sources and model, the same question was answered with different wording on
  two days, and identically three times within one session. The two runs above ran on
  different days, so part of the 15 changed answers may be session noise rather than
  the moved rule. Next: repeat one run after restarting Ollama, to measure how many
  answers change when nothing changes.

## Next

The remaining errors are details the 7B changes despite the rules. Further rules would
tune the prompt to these 23 questions. The next lever is a stronger model: week 4 runs
the same questions and labels on Azure.



# Run 7 – A hosted model: `gemini-3.5-flash-lite` (2026-12-03)

Same 23 questions, same prompt (the "language rule first" prompt of Run 6), same
retrieval (bge-m3 on Ollama, numpy index, semantic mode). Only the chat model changes:
`gemini-3.5-flash-lite` through Gemini's OpenAI-compatible endpoint, with
`LLM_REASONING_EFFORT=low`. Answers in `data/runs/rag_week4-gemini_gemini-3.5-flash-lite.jsonl`.

Setup notes:

- `gemini-2.5-flash` is no longer served to new accounts (HTTP 404).
- Gemini 3 models reject `reasoning_effort: none` with HTTP 400 ("invalid argument");
  `low` works. The local `qwen3:8b` setting cannot be carried over.

| | `qwen2.5:7b` (Run 6) | `gemini-3.5-flash-lite` |
|---|---:|---:|
| Faithful | 14 | **21** |
| Partly faithful | 7 | 2 |
| Unfaithful | 2 | 0 |
| Facts included | 21/27 | **27/27** |
| Cites expected doc | 11/12 | 12/12 |
| Answered with citations | 17/18 | 18/18 |
| Correct declines (metric) | 5/5 | 1/5 |
| Correct declines (by content) | 5/5 | 5/5 |
| Invented citations | 0 | 0 |
| Seconds per question | 68 | 0.9 |

Faithfulness labels use the definitions of Run 5. They were drafted with an AI assistant
and accepted on review without changes (`data/runs/week4-gemini_labels_draft.json`,
review sheet in `data/runs/week4-gemini_da_giudicare.md`).

## What changed

- **Every error that Run 6 never fixed is gone**: freezes while editing are no longer
  reported as freezes while saving; Restore Purchases is on the Premium screen; the VHS
  crash happens "sometimes"; no invented effect names in the praise question; the lag
  and the "no problems" review are attributed to the right reviews; the 1280-pixel limit
  is given for Datamosh only.
- **More complete answers**: all 27 expected facts, where the rules of Run 6 had cost
  completeness on the 7B.
- **Remaining errors** (both partial): a decline that misses a cited review complaining
  that the language cannot be changed; a 5-star review ("VHS EFFECT DOESNT LIKE VHS")
  turned into a complaint that the effect does not work.

## The decline metric breaks again

Four of the five unanswerable questions are declined correctly ("the sources do not
cover…") but cite all 8 retrieved sources, so the metric "decline = no citations"
scores them as failures. This is the same break seen with `qwen3:8b` in Run 4: the proxy
held for the 7B only.

## Findings

- **A stronger model fixes what prompt rules could not**, at the same prompt: 21
  faithful answers against 14, no unfaithful answers, and no loss of completeness.
- **About 75 times faster** than the 7B on the laptop CPU.
- One run on 23 questions: the direction is clear, the exact size would need a repeat
  run.

## A prompt rule: no citations for "the sources do not cover it"

The rule about missing information gained one sentence: "this sentence has no
citations: do not cite sources that do not cover the topic". Run
`week4-gemini-nocite`, same model, retrieval and questions.

| | `week4-gemini` | `week4-gemini-nocite` |
|---|---:|---:|
| Faithful | 21 | **22** |
| Partly faithful | 2 | 1 |
| Unfaithful | 0 | 0 |
| Facts included | 27/27 | 27/27 |
| Cites expected doc | 12/12 | 12/12 |
| Answered with citations | 18/18 | 18/18 |
| Correct declines (metric) | 1/5 | **5/5** |
| Seconds per question | 0.9 | 1.0 |

Labels for the 22 changed answers were drafted with an AI assistant and accepted on
review without changes (`data/runs/week4-gemini-nocite_labels_draft.json`, review sheet
in `data/runs/week4-gemini-nocite_da_giudicare.md`).

- **The declines lose their citations**: all five unanswerable questions now say
  "the sources do not cover…" with no sources, so the existing metric scores them right.
- **The rule also applies inside answers**: `freeze-on-save` and `app-stability` no
  longer cite unrelated documentation to say that the documentation is silent.
- **22 of 23 answers changed wording** (retrieval identical): even with a hosted model,
  one added sentence rewrites almost every answer. The quality held.
- The VHS review is now reported literally. `app-language` still says the sources are
  silent, though a retrieved review complains that the language cannot be changed.

## Next

1. Week 4 on Azure: compare with a Foundry model on the same labels.

# Run 8 – Hosted embeddings: `gemini-embedding-2` (2026-12-07)

Same 23 questions, same chat model (`gemini-3.5-flash-lite`) and prompt as
`week4-gemini-nocite` in Run 7. Only retrieval changes: both indexes rebuilt with
`gemini-embedding-2` at 1536 dimensions (`data/index_gemini`, `data/index_docs_gemini`),
replacing bge-m3. A deployed service cannot reach bge-m3 on the laptop, so this is the
step before Cloud Run.

## Setup

- **Asymmetric prefixes.** The model expects queries as
  `task: search result | query: {text}` and documents as `title: {title} | text: {text}`
  ("title: none" for reviews; the section path for documentation chunks). On one query
  and one review that answers it, the prefixes raised the cosine from 0.813 to 0.850.
  Three settings carry them (`EMBEDDING_QUERY_TEMPLATE`, `EMBEDDING_DOCUMENT_TEMPLATE`,
  `EMBEDDING_DIMENSIONS`); their defaults send bge-m3 exactly the text it got before.
- **Cost and limits.** About 270,000 tokens for both indexes, about $0.05. The paid tier
  allows 3,000 texts per minute for this model: the build waits and resends a batch on
  HTTP 429, and took 233 s for 11,692 reviews.
- **Gemini's compatible endpoint can return embeddings without an `index`.** The client
  now keeps the response order in that case, and fails if the number of vectors differs
  from the number of texts.

## Results

| | bge-m3 (`week4-gemini-nocite`) | `gemini-embedding-2` |
|---|---:|---:|
| Doc hit@3 | 12/12 | 12/12 |
| Cites expected doc | 12/12 | 12/12 |
| Correct declines | 5/5 | 5/5 |
| Facts included | 27/27 | 24/27 |
| Faithful / partly / not | 22 / 1 / 0 | 20 / 3 / 0 |
| Invented citations | 0 | 0 |
| Seconds per question | 1.0 | 1.1 |

The right documentation chunk stays in the top 3 for every how-to question, but the top
3 are in the same order for only 3 of 23 questions, and on average only 1.8 of the 5
retrieved reviews are the same. 19 of 23 answers changed. Labels for the changed answers
were drafted with an AI assistant (`data/runs/week4-gemini-emb_da_giudicare.md`).

## Better sources for specific questions

- **Freezes while saving**: for the first time a retrieved review reports crashes while
  saving videos. With bge-m3 the closest review was about freezes while editing, which
  every model since week 3 reported as an answer to the question.
- **Purchases after a new phone**: five reviews with exactly that problem, where bge-m3
  found more general ones.
- **Ads, Datamosh problems**: more relevant complaints, including a new one about camera
  permissions.

## Worse sources for general questions: the language of the query

For short, general questions the new model prefers reviews in the language of the
question. "Which effects are praised?" retrieves five Italian reviews ("Ottimi effetti")
where bge-m3 retrieved reviews in three languages; "is the app stable?" retrieves Italian
reviews that praise the app without mentioning stability, and loses the review about
lags (fact missing). "What problems does VHS have?" loses the 2025 report that the effect
is not saved. The reviews are mostly English with many smaller languages: bge-m3 matched
meaning across languages, the new model also matches the language itself.

## Findings

- **Hosted embeddings keep the documentation retrieval** (12/12) and change review
  retrieval almost completely. Faithfulness stays high: no unfaithful answer.
- **Specific questions gain, general ones lose.** The difference of two partly faithful
  answers is within what one run on 23 questions can show; the change in sources is
  clearer than the change in labels.
- Checked live on 2026-12-10 that the refactoring left bge-m3 retrieval unchanged:
  `compare_retrieval` on `week3-lang` finds the same sources for 23/23 questions, in the
  same order for 22 (one pair of reviews swaps places on "what problems does VHS have?").

## Next

1. Cloud Run with `gemini-embedding-2`: the index in Cloud Storage, the key in Secret
   Manager.
2. Experiments on the language effect: query translated into English before retrieval,
   or `gemini-embedding-001`, on the same labels.


# Run 9 – An agent that picks the tool (2026-12-09)

A LangGraph agent (`app/agent.py`) with two tools: `search_sources`, the same retrieval as
`/ask` returning sources with their ids, and `effects_report`, the per-effect figures over
every review that names an effect ([effects.md](effects.md)). The model either calls tools
or answers; after 3 tool rounds it must answer; citations are verified as in `/ask`. Chat
model `gemini-3.5-flash-lite`, reasoning effort low, `gemini-embedding-2` indexes.

The question set grows to 29: the 23 point questions plus 6 aggregate ones ("which effect
is liked most?", "which has the most bug reports?", one in English, one that needs both
tools). Each question now states the tools it needs and the tools that cannot help
(`tools_required`, `tools_forbidden`); `scripts/eval_agent.py` scores the choice.

## Results

| | `/ask` | Agent v1 | Agent v2 | Agent v3 |
|---|---|---|---|---|
| Tool choice, 23 point questions | – | 23/23 | 23/23 | 23/23 |
| Tool choice, 6 aggregate questions | – | 6/6 | 6/6 | 6/6 |
| Facts, aggregate questions | 0/6 | 6/6 | 6/6 | 6/6 |
| Facts, point questions | 24/27 | 23/27 | 22/27 | 22/27 |
| Documentation hit / cited | 12/12 | 12/12 | 12/12 | 12/12 |
| Correct declines | 5/5 | 4/5 | 5/5 | 5/5 |
| Invented citations | 0 | 0 | 0 | 0 |
| Seconds per question (point) | 1.0 | 1.7 | 1.6 | 1.8 |

Agent v1 had a short prompt of its own; v2 shares the faithfulness rules of `/ask`
(`RAG_RULES`, the prompt of `/ask` unchanged) and adds three for the figures: they carry no
citations, rankings come only from `effects_report`, overlapping ranges mean no clear
winner. v3 makes the first `search_sources` call search the user's question verbatim, in
code, so the agent starts from the same sources as `/ask`; later calls use the model's own
query.

## Findings

- **The agent answers what retrieval cannot.** On the 6 aggregate questions `/ask` found
  no expected fact: three times it said correctly that its sources do not tell, three times
  it answered from 5 random reviews, plausible and without any statistical basis. The agent
  answered all 6 from the figures, quoting shares with their 95% range, and for "does VHS
  please users?" combined both tools (39% positive, plus cited examples).
- **The prompt rules carry over.** v1 concluded that "no web version seems to exist" from
  reviews asking for one; with the shared rules v2 says the sources do not mention it.
- **The agent writes its own search query, and that adds variance.** On "the app freezes
  when I save a video" v1 and `/ask` retrieved the review reporting exactly that; v2 searched
  with different words, lost it, and answered more cautiously (facts 1/2 → 0/2). v3 gets the
  review back (same sources as `/ask`), yet still scores 0/2: it groups five reviews in one
  sentence ("some users report problems while saving") where `/ask` lists them one by one.
  The remaining gap on point questions is in how the agent writes, not in what it finds:
  "ads" misses the keyword "fastidio" in an otherwise correct answer. Two facts out of 27
  are within the noise of one run, so the prompt is not tuned further on these questions.
- **A tool name used as a citation.** Once the agent wrote `[effects_report]` after the
  figures; the check ignores it (not an id), but the app shows it as text.
- **Several ids per bracket persist** (`[a, b]`) despite the rule, in `/ask` too: the
  citation check and the Android client accept both forms.
- **Cost:** about 2 model calls per question instead of 1, and 0.6 s more.

## Next

1. `/agent` endpoint on Cloud Run with the same rate limit as `/ask`, then the Android
   client.
2. A fresh set of point questions, written without looking at these answers, before
   comparing the agent with `/ask` again.

# Run 10 – Guards for small models (2026-12-16)

Four changes to the agent, from the architecture audit and from a local run where
`qwen2.5:7b` answered "the sources do not cover it" without calling any tool:

1. **No answer before a tool.** A first reply without tool calls is dropped and the
   question is searched in code; the model answers from what it finds. The injected call
   carries Gemini's documented `skip_thought_signature_validator`, which Ollama ignores.
2. **Rankings computed in code.** `effects_report` now returns, for each share, the
   effects in order and whether the leader's 95% range is above the runner-up's
   (`leader_is_clear`), plus orders by count. Counts and shares disagree on real data: the
   highest bug share is GIF, the most bug reports are VHS. The prompt says which kind of
   ranking answers which kind of question, and to describe rankings in words, not field names.
3. **The verbatim first search only in the first round.** After `effects_report` the
   model's own query stands ("ANAGLYPH problemi recensioni"); v3 replaced it with the
   question and lost the effect name.
4. **`agent_ask --trace`** prints each step and the query actually searched.

The question set grows to 30 with a two-step question: "which problems do users report on
the most liked effect?" (`effects_report`, then `search_sources`).

## Results

| | Gemini, Run 9 (v3) | Gemini, now | qwen2.5:7b, before | qwen2.5:7b, now |
|---|---|---|---|---|
| Tool choice, 23 point questions | 23/23 | 23/23 | 0/23 | 22/23 |
| Tool choice, aggregate questions | 6/6 | 7/7 | 5/7 | 4/7 |
| Facts, point questions | 22/27 | 24/27 | 0/27 | 24/27 |
| Facts, aggregate questions | 6/6 | 7/7 | 5/7 | 4/7 |
| Documentation hit | 12/12 | 12/12 | 0/12 | 12/12 |
| Answered with citations (point) | – | 18/18 | 1/18 | 9/18 |
| Correct declines | 5/5 | 5/5 | 5/5 | 3/5 |
| Invented citations | 0 | 0 | 13 | 0 |
| Seconds per question (point) | 1.8 | 1.5 | 40 | 179 |

The qwen runs ran on a MacBook Air; "before" is the same 30 questions with the code in
`app/` set back to Run 9 (`git stash push app/`).

## Findings

- **Gemini: no regression.** Same scores within one run's noise; the two-step question
  works (effect from the figures, then a search for its problems).
- **qwen: the guard turns a model that never searched into one that does.** Before, it
  answered 22 of 23 point questions from memory, with 13 invented citations and no expected
  fact; its 5/5 declines were declines of everything. Now it searches every time: 24/27
  facts, the expected document retrieved 12/12, no invented citation.
- **qwen still cites half as often** (9/18) and writes ids in other forms
  (`(id: a916060ae30a)`). It declines 3/5: it states "there is no web version" as a fact,
  the mistake Gemini made before `RAG_RULES`.
- **qwen ignores `effects_report` when the guard has already searched.** On "which effect
  is liked most?" it answered without tools, the guard searched, and it never asked for the
  figures. On the two-step question it went straight to search and named Zalgo, in both
  runs. A 7B model needs a code router for aggregate questions, not a better prompt.
- **"Which effects do users like least?" has two defensible answers.** Lowest positive
  share is GHOST (the expected fact), highest negative share is WARP (70%, range 40–89,
  few mentions). Gemini lists every effect by negative share, GHOST fourth, and passes; qwen
  names only WARP and GIF and fails the check. The
  expected fact stays as it is: changing it after reading the answers would fit the set to
  the model.
- **The second step depends on the model's query.** One Gemini run found the review on
  image quality loss after the 3D effect, the next did not and said the reviews give no
  details. Filtering the search to reviews that name the effect would make it reliable.
- **Cost:** qwen takes 3 minutes per point question on a laptop now that it reads sources;
  local runs are for checking robustness, not for serving.

## Next

1. Metadata filtering: `search_sources` with an `effect`, searching only reviews that name it.
2. A fresh set of point questions, written without looking at these answers.
