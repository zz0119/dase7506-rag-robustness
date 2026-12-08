# Effects of distractor count and evidence position

We evaluated Qwen3-4B-Q4_K_M on 200 paired questions from the project's filtered HotpotQA distractor validation subset. Each question appeared in 10 conditions (2,000 scored records). Of these, 1,996 generations stopped normally and 4 reached the 128-token output limit. Under Member 2's scoring rule, output-limit failures received zero EM and F1 and remained in each condition's denominator of 200. We concatenated two complete supporting passages with nested sets of same-question distractors. Within each nonzero distractor count, the two supporting passages moved as an intact block. Passage texts, the order within the block, and the relative ordering of distractors were held constant. The middle position was defined by paragraph count. We scored each prediction against the original answer using HotpotQA exact match (EM) and token-overlap F1 and averaged each metric across questions.

## Results

With the evidence first, adding 6 distractors changed EM from 50.00% to 46.50% and F1 from 63.87% to 60.56%. The paired effect on F1 was -3.31 [-7.53, +0.88] percentage points (pointwise 95% percentile interval from 5,000 question-level bootstrap replicates). 14 questions lost an exact match and 7 gained one.

Across the evidence-first count levels (0 → 2 → 4 → 6), mean EM was non-monotonic and mean F1 was non-monotonic. The middle placement scored below both endpoints on F1 at 0 of the 3 noise levels with all three placements.

Moving the evidence block from the beginning to the middle changed F1 by -2.31 [-6.87, +2.40] points at 2 distractors, -5.39 [-10.53, -0.33] points at 4 distractors, -9.43 [-14.34, -4.71] points at 6 distractors. The intervals describe individual contrasts and are unadjusted for multiple comparisons.

| Distractors | Position | Questions | Output-limit failures | EM (%) | F1 (%) | Mean input tokens |
|---:|:---|---:|---:|---:|---:|---:|
| 0 | begin | 200 | 0 | 50.00 | 63.87 | 322.0 |
| 2 | begin | 200 | 0 | 46.50 | 60.79 | 604.7 |
| 2 | middle | 200 | 1 | 46.00 | 58.48 | 604.7 |
| 2 | end | 200 | 0 | 42.50 | 55.60 | 604.7 |
| 4 | begin | 200 | 1 | 48.50 | 61.33 | 897.6 |
| 4 | middle | 200 | 1 | 44.50 | 55.94 | 897.6 |
| 4 | end | 200 | 0 | 38.00 | 49.79 | 897.6 |
| 6 | begin | 200 | 0 | 46.50 | 60.56 | 1199.9 |
| 6 | middle | 200 | 1 | 39.50 | 51.13 | 1199.9 |
| 6 | end | 200 | 0 | 35.50 | 47.89 | 1199.9 |

![Paired test conditions](answer_quality.png)

The previous implementation produced 50.00% EM and 63.60% F1 on the same 200 clean inputs. Comparing the local clean rerun to the earlier answers yielded EM and F1 differences of +0.00 [-2.00, +2.00] and +0.27 [-0.92, +1.62] points. All treatment contrasts use the local rerun under the same inference configuration as the distractor conditions.

The count manipulation jointly changes input length and distractor content. Only the position manipulation preserves the full passage set. Inference is limited to this filtered English extractive-answer subset in which both supporting documents are present.

A qualitative review found an inconsistent premise in question 5a7280105542994cef4bc2e4: the question names Jumpship, whereas the supporting passage attributes Limbo to Playdead. All original questions and references were retained, so source-question quality also limits interpretation.
