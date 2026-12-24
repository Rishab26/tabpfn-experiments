# Impress the Grandmaster: steering Autofit on 700,000 employees

**Advent of TabPFN, Door 03, Track A.** Kaggle
[Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12):
predict which synthetic employees leave. 699,689 training rows, 299,867 test rows,
27 columns, scored by ROC AUC.

**Short answer: Autofit improved on plain TabPFN-4 by 0.0005 on one held-out fold, and
the gain came from steering it towards how this data was generated. It is a small gain,
and it is not a top leaderboard result.**

| | ROC AUC |
|---|---:|
| Plain TabPFN-4 (Autofit's baseline), fold 0 | 0.83639 |
| Best single Autofit experiment (008), fold 0 | 0.83675 |
| **Autofit ensemble (50% 008, 25% baseline, 25% 003), fold 0** | **0.83694** |
| Kaggle public leaderboard, experiment 005 (submitted 23 Dec) | 0.83750 |
| **Kaggle public leaderboard, 50/50 blend of 008 and plain TabPFN-4** (submitted 24 Dec) | **0.83819** |

The 0.83819 submission ranked about 1,178th of 2,802 teams on 24 December. On fold 0 that
two-model blend scored 0.83688. We used it instead of the full Autofit ensemble because
predicting with all three members would have gone over the daily token limit.

![Scores on fold 0](results/scores.png)

[Autofit's session report](results/autofit-report-711d6e.html) (download and open in a
browser) · [the code of every experiment](autofit_experiments/)

## How to read the leaderboard score

**0.83819 uses no public-leaderboard fitting and no one else's predictions.** We chose the
blend on fold 0, not by its public score, and made two submissions in all.

That matters in this competition. On 24 December the leader had 0.84610, and several public
notebooks score above 0.84. One of them,
[NARWHAL](https://www.kaggle.com/code/omralinovtllama/s6e12-narwhal-public-super-blend),
openly explains how: it combines the public scores of about 900 submissions to estimate the
hidden public labels, then re-sorts its predictions to match. The public score covers about
20% of the test rows, so that kind of gain is not expected to carry over to the final
ranking. We do not know how every team above 0.84 got there. The best stacks we found that
rely on cross-validation instead score about 0.8388 to 0.8389, using hundreds of public models.

## What we told Autofit, and what it changed

We analysed the data before spending tokens, then passed on what we found. Every
experiment needed our approval before it ran.

| What we told it | What Autofit built | Fold 0 | Change vs baseline |
|---|---|---:|---:|
| Numbers come from a small fixed menu (burnout has only 91 values) and were copied from a 5,000-row original table | **002**: leaving rate of each exact value in the original table | 0.83612 | −0.00027 |
| Use the 700,000 training rows for those rates instead, and add column pairs and one overall risk score | **003**: out-of-fold rates, up to 8 pairs, risk score (63 columns) | 0.83660 | +0.00021 |
| Test whether the risk score alone carries that gain | **005**: raw columns + one risk score (28 columns) | 0.83654 | +0.00015 |
| Learn all exact values together, so related columns are not counted twice | **007**: raw columns + one *joint score* | 0.83658 | +0.00020 |
| Give it everything, plus how often each value occurs | **008**: rates, pairs, counts and joint score (90 columns) | 0.83675 | +0.00037 |

**The steering that mattered most** was the edit to 003. Autofit's draft had
single-column rates only; we asked for pairs and a risk score before approving it. The
experiment before it, using the original table, had scored below the baseline.

**The joint score** is one regularised logistic regression over every exact value of all
27 columns plus coarse and fine bins. Alone it reaches 0.83557 with no TabPFN at all. For
training rows it is always computed out of fold, so no row's own label reaches it.

## Is the gain real?

Paired differences on the same 139,938 rows, ± one standard error:

| Comparison | Difference in AUC |
|---|---:|
| 008 − baseline | +0.00037 ± 0.00015 |
| 008 − 003 | +0.00016 ± 0.00011 |
| 008 − 007 | +0.00017 ± 0.00009 |
| 007 − baseline | +0.00020 ± 0.00013 |

008 beats the baseline by about 2.5 standard errors. Differences between the
steered experiments are too small to rank them with confidence.

## What did not work

* **The original 5,000 rows.** Rates from them (002) were worse than no rates at all.
* **Boosted trees.** Four LightGBM and XGBoost models averaged 0.83661 on fold 0 (0.83655
  over five folds). Mixing them 50/50 with our TabPFN blend changed it by +0.00001 ± 0.00006.
* **NVIDIA Kumo Tabular**, another tabular foundation model, on a Modal H100. It scored
  0.83265 with 60,000 rows of context, 0.83394 with 200,000 and 0.83434 with all 559,751:
  0.00205 ± 0.00019 behind plain TabPFN-4, and it lowered the blend at the weights we tried.
* **Dropping `job_role`.** Alone it barely separates leavers (0.517 AUC), and removing it
  changed nothing in a local test, so we skipped that experiment (006).

## Limitations

* **One fold.** One experiment on this table takes about 1M TabPFN tokens per fold and
  the daily limit is 5M, so we scored fold 0 only. We chose experiments and ensemble
  weights on that same fold, so 0.83694 is probably slightly optimistic.
* **The leaderboard is not proof of the gain.** It uses about 20% of the test rows, and we
  did not submit plain TabPFN-4 for comparison.
* **Public notebooks score higher.** The best single public models we looked at reach
  about 0.8374 out of fold, and a stack of 393 public models reaches 0.8378. We used them
  to see which ideas had been tried and to compare scores; none of their predictions are
  in our models.
* This was written with Claude Code, which also ran the local analysis and drafted the
  notes to Autofit.

## Run it

You need a Kaggle API token, a [TabPFN API token](https://platform.priorlabs.ai) and
[Autofit](https://docs.priorlabs.ai/autofit/installation). Join the competition first.

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
kaggle competitions download playground-series-s6e12 -p data && unzip -d data data/playground-series-s6e12.zip
python src/make_folds.py                       # adds the shared 5-fold split -> data/train_folds.csv

# Autofit, first fold only, reviewing each experiment
autofit start data/train_folds.csv --target attrition --drop id --metric roc_auc \
  --single-fold --approval --max-iterations 6 --test-set data/test.csv \
  --table original=data/original/employee_attrition_hr_2026.csv --context "..."

# Boosted trees on five folds (no TabPFN tokens)
mkdir -p data/trees && python src/trees/make_joint.py 0 1
python src/trees/train.py lgb_raw lgb raw 6 .05 3500 01234
```

The `original` table is the public 5,000-row dataset the competition data was generated
from; only 002 learns from it, but every script loads it. The scripts in
`autofit_experiments/` run inside an Autofit session, not on their own; pass them to a
new session with `--script`.

| Path | What it is |
|---|---|
| `results/autofit-report-711d6e.html` | Autofit's own session report |
| `autofit_experiments/` | The scripts Autofit wrote. 004 and 006 were never run |
| `src/trees/` | Joint score, LightGBM and XGBoost on five folds |
| `src/kumo/` | NVIDIA Kumo Tabular on Modal |
| `src/error_analysis*.py`, `src/feature_check.py` | Where the errors are, and which columns matter. These need the public out-of-fold bank in `data/bank/`, which is not included |
