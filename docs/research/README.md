# Research: is model merging worth it once you pay for the experts?

LexiMind's study compares four ways of getting one model that handles several book
classification tasks, under one matched training budget:

| Arm | What is trained | Deployed encoders |
| --- | --- | --- |
| Joint | One LoRA adapter on all tasks, with a head per task | 1 |
| Specialists | One LoRA adapter per task; the budget is split across them | one per task |
| Task arithmetic | The same specialists, merged by summing their weight deltas | 1 |
| TIES | The same specialists, merged with trimming and sign election | 1 |

Merging papers usually start from experts that already exist. Here the cost of
training the specialists is charged to the merged arms, so the comparison asks
whether merging beats simply training jointly with the same compute. This is a
controlled replication on book data, not a new merging method.

The protocol is fixed in [`merge_study.json`](../../configs/research/merge_study.json)
and implemented in [`src/research/merge_study.py`](../../src/research/merge_study.py).

## Design

- **Tasks.** Book genre (15 labels) and topic (23 labels) from the
  [Blurb Genre Collection](https://www.inf.uni-hamburg.de/en/inst/ab/lt/resources/data/blurb-genre-collection.html)
  (BGC), predicted from title and blurb. The third task is narrative emotion from
  [CR4-NarrEmote](https://aclanthology.org/2025.emnlp-main.493/): given a passage
  and a highlighted character, predict the distribution of annotators' emotions.
  The provider maps each annotator's free-text answer to one of eight NRC
  categories (`NRC_TopEmotion`). The mapping is automatic, so the labels are only
  partly human; a strict majority of annotators agree in 69% of multi-annotator
  pairs. This task differs from BGC in both input domain and output type: one
  softmax distribution instead of independent labels.
- **Duplicate-aware splits.** 849 groups of matching BGC records (shared blurbs,
  ISBNs, or title and author) crossed the official splits, including 274 identical
  blurbs. Groups are kept together: 58,889 train, 14,630 dev and 18,326 test
  records, with 49 ambiguous records quarantined. CR4's 38,209 passage-character
  pairs are grouped by linked source documents and split 24,455 / 6,111 / 7,643.
  Dev is halved by group:
  `dev_select` picks thresholds, regularisation and merge coefficients, while
  `dev_report` is used for development reporting. The test split stays sealed
  until the final run.
- **Labels and metrics.** BGC publisher labels are treated as complete, so an
  absent label is a negative. The primary metric is macro average precision for
  genre and topic, and macro-F1 against the unique majority label for emotion.
  We also report micro-F1 and macro-F1 for genre and topic, and accuracy and
  annotator agreement (the share of annotators who chose the predicted category)
  for emotion. Labels with fewer than 5 positives in the evaluated split are left
  out of the averages and listed. Each genre or topic run uses one decision
  threshold, chosen on `dev_select` by micro-F1. The mapped 15/23-label
  vocabularies differ from BGC's 146 raw categories, so numbers are not directly
  comparable with published BGC results.
- **Model.** The from-scratch FLAN-T5-base encoder (`src/models/`) loaded with
  pinned weights, reading up to 512 tokens. LoRA rank 16, alpha 32, sits on every
  attention and feed-forward projection; each task has a mean-pooled linear head.
  Every arm of a seed starts from an identical base and heads, which merging
  requires.
- **Loss.** Per-example negative log-likelihood, summed over a task's labels:
  sigmoid cross-entropy for genre and topic, soft cross-entropy for emotion. A
  joint BGC batch adds its genre and topic losses.
- **Budget.** Examples processed (updates × batch 32). Each specialist gets 3,680
  updates (two BGC epochs). The joint adapter gets their total, 11,040 updates,
  drawing two BGC batches for every CR4 batch. A joint BGC batch supervises genre
  and topic in one pass, so at equal compute the joint arm sees each book's labels
  twice as often as a specialist does. That is a real advantage of joint training,
  and the matched-label run below measures how much of the result it explains.
- **Merging.** Merges reuse the specialists and pick their settings on `dev_select`
  by the mean primary metric. Task arithmetic searches six scales from 0.2 to 1.2.
  TIES searches four scales from 0.5 to 2.0 at densities 0.2 and 0.5. The examples
  read during each search are reported next to the training cost.
- **Decision rule.** A merge matches the joint adapter on a task when the 95%
  interval of (merge − joint) on the primary metric lies above −0.02. It matches
  overall only if it does so on all three tasks. The test split decides; anything on
  `dev_report` is provisional.
- **Uncertainty.** Five seeds (17, 29, 41, 53, 67) and 1,000 bootstrap resamples
  over book or document groups. Arms are compared on the same seeds and resamples.
  Each interval combines the bootstrap variance with the variance between seeds,
  using a t quantile with four degrees of freedom.
- **Baseline.** TF-IDF unigrams and bigrams with one-vs-rest logistic regression.
  C is tuned on the `dev_select` primary metric over 1–4,096.

### Secondary runs

These come after all five primary seeds and answer the two obvious objections.

- **A quarter of the budget** (920 updates per specialist, 2,760 joint). How long
  experts train changes how well they merge, and the literature disagrees on the
  direction (see [Related work](#related-work)). One budget could favour either side.
- **Joint with matched labels** (7,360 updates, alternating BGC and CR4). Every task
  sees exactly as many labelled examples as its specialist, at two thirds of the
  compute.

### Changes made before any neural run finished

The protocol was revised on 21 December 2026. No neural run had completed under
the October version, so no result influenced these changes. Gradient ratios were
measured on 96 training examples per source.

| October version | Problem | Now |
| --- | --- | --- |
| Genre and topic losses averaged over labels | At initialisation, emotion's gradient on the shared adapter was 22× genre's and 39× topic's. One Adam state would have followed emotion, handicapping the joint arm | Losses summed over labels; the ratios fall to about 1.5× and 1.7× |
| 256-token limit | Cut 38% of book texts, while TF-IDF read them whole | 512 tokens; 5% of books are cut. Sorting each batch by length keeps the cost close to the old limit |
| Report compared each arm with TF-IDF only | Never computed merge − joint, the actual question | Paired contrasts and the decision rule above |
| Intervals covered new books only | Ignored seed noise, which reached 6.9 points in the earlier pilots | Seed variance included |
| No way to score a finished run on another split | The test split would have needed full retraining | `evaluate` reloads the saved adapters |

## Related work

Two recent papers study how long experts should train before merging, and disagree.
[Horoi et al.](https://arxiv.org/abs/2506.14126) find that merges of T5 and CLIP
experts peak early and degrade with longer training, TIES included.
[Kozodoi et al.](https://arxiv.org/abs/2607.11997) find that TIES merges of QLoRA
experts peak well past the experts' own optimum, while simple averaging degrades.
[Zhang and Zhou](https://arxiv.org/abs/2505.22934) report merged LoRA models scoring
18 to 33 points below the separate experts on GLUE. None of the three compares
against joint training at the same total cost.
[Georgakilas et al.](https://arxiv.org/abs/2607.24465) match compute between two ways
of training experts for vision models, but not against joint training. This was a
targeted search in December 2026, not a systematic review.

## Status

| Step | State |
| --- | --- |
| 1. Duplicate-aware data and closed-world labels | Done |
| 2. Tuned TF-IDF baseline | Done |
| 3. The four arms, secondary runs and report | Done |
| 4. Pilot on seed 7 | Done, 22 December 2026 |
| 5. Five primary seeds, then the secondary runs | Not started |
| 6. Final test-split run and write-up | Last |

The pilot uses a seed outside the study. It measured time and memory on the 4070
and checked the specialists against TF-IDF. The training recipe may change after the
pilot, but not once the five seeds start.

## Results so far (`dev_report`)

**These come from one pilot seed and are provisional.** They will not be part of the
study averages.

| System, full budget | Genre macro-AP | Topic macro-AP | Emotion macro-F1 |
| --- | --- | --- | --- |
| Tuned TF-IDF | 0.687 [0.667, 0.710] | 0.749 [0.733, 0.769] | 0.488 [0.466, 0.511] |
| Specialist adapter | 0.648 [0.628, 0.670] | 0.747 [0.730, 0.768] | 0.592 [0.569, 0.613] |
| Joint adapter | 0.667 [0.646, 0.690] | 0.777 [0.760, 0.797] | 0.582 [0.561, 0.603] |
| Merged, task arithmetic | 0.162 [0.154, 0.172] | 0.543 [0.527, 0.567] | 0.231 [0.211, 0.251] |
| Merged, TIES | 0.181 [0.173, 0.192] | 0.518 [0.505, 0.540] | 0.308 [0.289, 0.328] |

- **Both merges fall far below the joint adapter on all three tasks.** They also do at
  a quarter of the budget.
- **LoRA beats TF-IDF clearly on emotion only.** On topic the joint adapter is ahead
  and the specialist is level. On genre both are behind.

Genre and topic cover 7,369 books, emotion 2,904 passages. Brackets are 95% group
bootstrap intervals and leave out the variation between seeds. Erotica has 2
`dev_report` positives and is excluded from genre averages. TF-IDF chose C = 4,096
for genre, 1,024 for topic and 4 for emotion. The genre value is the largest in its
grid, but a larger one does not help: on `dev_select`, macro-AP is 0.704 to 0.705 at
every C tried from 256 to 65,536.

## Commands

```sh
python scripts/research.py merge-study prepare                          # rebuild and verify the pinned rows
python scripts/research.py merge-study lexical outputs/merge-study/v2   # CPU only
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python scripts/research.py merge-study run outputs/merge-study/v2 --device cuda --seeds 7
python scripts/research.py merge-study run outputs/merge-study/v2 --device cuda
python scripts/research.py merge-study run outputs/merge-study/v2 --device cuda --stage secondary
python scripts/research.py merge-study report outputs/merge-study/v2 \
  --output research/results/merge_study.json
```

`run` skips finished runs, so it can be stopped at any time and restarted with the
same command. A training run resumes from a checkpoint at most two minutes old; an
interrupted merge starts again. Every run records its commit, its
protocol and its data hashes, and the report refuses runs made under another
protocol. The report leaves the pilot seed out of the study averages.

For the final step, set `test_sealed` to `false` in the protocol and commit that
change. Then run `merge-study evaluate outputs/merge-study/v2 --device cuda` and
`merge-study report` with `--split test`.

`prepare` needs the CR4 file from the URL in the protocol, which also pins its MD5,
and the BGC archive with its partition overlay. The overlay was made with the
website's September catalogue, so put that copy in place while you build it:

```sh
git show 45c9ba6:web/data/books.json > web/data/books.json
for step in bgc-source bgc-groups book-fields book-groups-review book-partitions; do
  python scripts/research.py $step || break
done
git restore web/data/books.json
```

## Earlier pilots, September–October 2026

These used a different design that treated a missing label as unknown rather
than negative, so they could only report recall at k. They remain in
[`research/results/`](../../research/results/) with their configs and audits; the
detailed write-ups are in git history up to commit `acf13cb`.

- **Native runtime.** The from-scratch FLAN-T5 port matches the reference model,
  LoRA checkpoints move between the M5 and the RTX 4070, and a merged checkpoint
  reloads through ordinary inference.
- **Genre/topic recall, 4,096 → 16,384 training books.** Rank-4 LoRA on the
  attention queries and values, trained with a per-facet softmax, beat a frozen
  encoder. At 4,096 books it fell short of a TF-IDF centroid baseline on genre and
  roughly matched it on topic. At 16,384 books it edged past that baseline on
  group recall but not on label recall. Those choices handicapped
  the neural model, which is why the current protocol uses full-projection LoRA,
  sigmoid cross-entropy and a tuned logistic-regression baseline.
- **Loss weighting.** Inconclusive: the two-seed difference between identical runs
  (up to 6.9 points) exceeded the measured effects (−3.0 to +2.5 points).
- **Reinforcement learning.** In matched pilots, supervised cross-entropy beat RL
  on book-text reconstruction in both seeds, and only 8 of 128 RL groups produced
  updates. RL is out of scope: every task here has direct labels.

Undergraduate results remain [historical](../RESULTS.md) and have not been reproduced.
