# What do 10 million rows buy you? TabPFN-4 on failing hard drives and late flights

**Track: Apply it.** Two public datasets with 10M training rows each, one
classification and one regression. On each we ran TabPFN-4 at 100k → 10M rows,
TabPFN-3.5 at 100k and 1M, and LightGBM at every size, all scored on the same
held-out future month.

**Short answer: 10M rows help a lot when the thing you predict is rare. They don't
help when the target is noisy and heavy-tailed.**

| | 🖴 Hard-drive failures (classification) | ✈️ Flight delays (regression) |
|---|---|---|
| Question | Will this drive fail in the next 30 days? | How many minutes late will this flight arrive? |
| Data | [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data): daily SMART telemetry of ~340k drives | [US DOT/BTS on-time data](https://www.transtats.bts.gov/): every US domestic flight |
| Training pool | 10M random drive-days, Jul 2025 – Jun 2026 (of 121M) | the latest 10M flights, Mar 2025 – Aug 2026 |
| Test set | August 2026: all 9,207 pre-failure drive-days (686 drives) + 90,793 healthy ones, weighted to the true 0.08% rate | 20,000 flights from September 2026 |
| Why scale should matter | Failures are rare: 100k rows hold **105** failure examples, 10M hold **10,047** from 4,105 drives | ~350 airports × 15 airlines × departure hours: a long tail of routes |
| **What 10M rows bought** | **PR-AUC 0.085 → 0.152 (+79%)**, ROC AUC 0.906 → 0.918, strictest alerts catch 21% → 28% of failures. Gains over 100k and over 1M hold up in a paired bootstrap | **Nothing.** Best MAE at 1M. At 10M a handful of absurd predictions appear (see below) |

![Hard drives: accuracy vs training rows](results/scale_backblaze.png)
![Flights: accuracy vs training rows](results/scale_flights.png)
![Runtime vs training rows](results/runtime.png)

## What we found

**1. Rare events are where 10M rows pay off.** On hard drives, TabPFN-4 improves at
every size, and the gain is biggest on the metrics that are about the rare class:

| TabPFN-4, hard drives | 100k | 300k | 1M | **10M** |
|---|---:|---:|---:|---:|
| ROC AUC | 0.906 | 0.908 | 0.911 | **0.918** |
| PR-AUC | 0.085 | 0.109 | 0.130 | **0.152** |
| Failures caught when flagging the top 0.1% of drive-days | 21.3% | 24.3% | 25.1% | **28.0%** |
| Failures caught when flagging the top 1% | 53.7% | 56.9% | 58.2% | 58.2% |
| Failing drives flagged ≥ 7 days before they died (1% alert rate) | 54.7% | 57.0% | 57.6% | **57.9%** |
| ROC AUC on rarely seen drive models (< 100k rows in pool) | 0.936 | 0.928 | 0.933 | **0.957** |

For operations, the 0.1% row matters most: if you can only check a few drives a
day, 10M rows of context catch about 30% more of the drives about to fail
than 100k do (28% vs 21%). At the looser 1% alert rate the gain levels off after 1M.

**Is the gain real?** One test month is one sample of drives, so we used a paired
bootstrap. We resampled whole drives 1,000 times and scored both runs on the same
resample each time. A difference whose 95% interval excludes zero is not explained by
which drives happened to fail in August ([`src/significance.py`](src/significance.py),
[`results/significance_paired.csv`](results/significance_paired.csv)):

| Hard drives, paired difference (95% CI) | PR-AUC | ROC AUC | Caught at 0.1% alert rate | Caught at 1% alert rate |
|---|---:|---:|---:|---:|
| TabPFN-4 **10M − 100k** | **+0.067** (+0.041, +0.098) | **+0.012** (+0.004, +0.019) | **+6.7 pts** (+3.4, +9.7) | **+4.5 pts** (+2.5, +6.4) |
| TabPFN-4 **10M − 1M** | **+0.022** (+0.004, +0.037) | **+0.007** (+0.001, +0.013) | +2.8 pts (−0.1, +5.2) | 0.0 pts (−1.3, +1.3) |
| TabPFN-4 − TabPFN-3.5, both at **1M** | **+0.019** (+0.003, +0.034) | **+0.012** (+0.005, +0.019) | **+3.2 pts** (+0.7, +5.7) | **+1.7 pts** (+0.4, +2.9) |
| TabPFN-4 10M − tuned LightGBM 1M (its best) | +0.031 (−0.005, +0.059) | **+0.024** (+0.014, +0.034) | **+3.8 pts** (+0.2, +6.7) | **+2.6 pts** (+1.0, +4.5) |

Going from 1M to 10M still improves ranking (PR-AUC, ROC AUC). For the strictest
alerts the gain is likely but not certain, and at the 1% alert rate there is none.

**2. TabPFN-4 beats TabPFN-3.5 at the same size, and LightGBM at every size.** At 1M
rows TabPFN-4 is better than TabPFN-3.5 on all four metrics (table above). Across
sizes the picture is mixed: TabPFN-4 on 100k has a slightly higher ROC AUC than
TabPFN-3.5 on 1M (0.906 vs 0.899, not significant), but a lower PR-AUC (0.085 vs
0.111). Against the best tuned LightGBM (0.894 ROC AUC at 1M), TabPFN-4 is ahead at
every size; at 10M the gap is significant on ROC AUC and both alert rates.
LightGBM's scores swing from size to size; we discuss why in the limitations.

**3. On flights, 10M rows did not help, and showed a failure mode worth knowing.**
Flight delays depend mostly on that day's weather and congestion, which no
schedule-time feature captures, so every model plateaus around 24–25 minutes MAE.
At 10M rows the context contains ~5,000 flights delayed by more than 1,000
minutes (up to 4,381). TabPFN-4's predicted distribution then puts a sliver of
probability on "16 hours late" for a few flights:

* `predict()` returns the **mean** by default. At 10M, 48 of the 20,000 test flights got
  predictions over 200 minutes (one 973). MAE went from 24.7 (1M) to 26.6 and RMSE
  from 53.7 to 59.2. These 1% of rows cause 82% of the MAE increase.
* The **median** of the same predicted distribution (`output_type="main"`) is
  more robust and is the right choice for MAE: 23.5 at 1M and 24.1 at 10M, better
  than LightGBM at 10M (25.0; paired difference −0.84 min, CI −1.13 to −0.53). But even
  the median has 7 absurd predictions at 10M, and 10M is reliably *worse* than 1M
  (+0.61 min, CI +0.38 to +0.88).
* Takeaway: with heavy-tailed targets, use the median and consider capping or
  log-transforming the target before giving the model 10M rows. We did not
  re-run with a transformed target.

**4. TabPFN-4 is ~10× faster than TabPFN-3.5.** At 1M rows the server spent
**13–16 s** predicting with TabPFN-4 versus **198–225 s** with TabPFN-3.5. At 10M,
TabPFN-4 takes 5.5–5.7 min on the server (6–7 min end to end, including uploading
10M rows from a home connection). The tuned LightGBM takes 27 min at 10M on an
8-core cloud machine.

## Results

<!-- RESULTS:START -->

**Flight arrival delay, Sept 2026 (regression)** — test set: 20,000 rows

| model | train rows | mae (95% CI) | rmse | wall time | server predict s | hardware |
|---|---:|---:|---:|---:|---:|---|
| LightGBM | 100,000 | 26.973 (26.358–27.608) | 53.839 | 0.0 min |  | Modal, 16 cores |
| LightGBM | 300,000 | 25.810 (25.201–26.457) | 53.841 | 0.1 min |  | Modal, 16 cores |
| LightGBM | 1,000,000 | 25.141 (24.535–25.814) | 53.696 | 0.2 min |  | Modal, 16 cores |
| LightGBM | 3,000,000 | 25.034 (24.445–25.698) | 53.900 | 1.0 min |  | Modal, 16 cores |
| LightGBM | 10,000,000 | 24.978 (24.365–25.655) | 53.995 | 6.3 min |  | Modal, 16 cores |
| TabPFN-3.5 | 100,000 | 24.384 (23.780–25.045) | 53.761 | 1.6 min | 4 | Prior Labs API |
| TabPFN-3.5 | 1,000,000 | 24.614 (24.023–25.304) | 54.502 | 3.4 min | 198 | Prior Labs API |
| TabPFN-4 | 100,000 | 24.657 (24.047–25.313) | 53.568 | 0.1 min | 3 | Prior Labs API |
| TabPFN-4 | 300,000 | 24.503 (23.883–25.174) | 53.617 | 0.2 min | 5 | Prior Labs API |
| TabPFN-4 | 1,000,000 | 24.721 (24.127–25.381) | 53.683 | 0.3 min | 13 | Prior Labs API |
| TabPFN-4 | 10,000,000 | 26.644 (25.951–27.389) | 59.235 | 6.0 min | 343 | Prior Labs API |
| TabPFN-4, median | 1,000,000 | 23.521 (22.873–24.234) | 55.727 | 0.3 min | 13 | Prior Labs API |
| TabPFN-4, median | 10,000,000 | 24.135 (23.467–24.911) | 58.253 | 6.0 min | 338 | Prior Labs API |

**Hard drive fails within 30 days, Aug 2026 (classification)** — test set: 100,000 rows

| model | train rows | roc_auc (95% CI) | pr_auc | wall time | server predict s | hardware |
|---|---:|---:|---:|---:|---:|---|
| LightGBM | 100,000 | 0.827 (0.804–0.850) | 0.047 | 0.1 min |  | Modal, 16 cores |
| LightGBM | 300,000 | 0.842 (0.821–0.862) | 0.047 | 0.1 min |  | Modal, 16 cores |
| LightGBM | 1,000,000 | 0.852 (0.831–0.871) | 0.054 | 0.2 min |  | Modal, 16 cores |
| LightGBM | 3,000,000 | 0.849 (0.830–0.868) | 0.056 | 0.3 min |  | Modal, 16 cores |
| LightGBM | 10,000,000 | 0.778 (0.755–0.801) | 0.055 | 0.4 min |  | Modal, 16 cores |
| LightGBM (tuned) | 100,000 | 0.876 (0.856–0.894) | 0.054 | 0.3 min |  | Modal, 16 cores |
| LightGBM (tuned) | 300,000 | 0.854 (0.833–0.875) | 0.050 | 0.5 min |  | Modal, 8 cores |
| LightGBM (tuned) | 1,000,000 | 0.894 (0.876–0.912) | 0.122 | 1.1 min |  | Modal, 8 cores |
| LightGBM (tuned) | 3,000,000 | 0.877 (0.857–0.896) | 0.103 | 5.7 min |  | Modal, 8 cores |
| LightGBM (tuned) | 10,000,000 | 0.876 (0.856–0.896) | 0.094 | 26.6 min |  | Modal, 8 cores |
| TabPFN-3.5 | 100,000 | 0.893 (0.875–0.911) | 0.066 | 0.2 min | 7 | Prior Labs API |
| TabPFN-3.5 | 1,000,000 | 0.899 (0.880–0.916) | 0.111 | 3.9 min | 225 | Prior Labs API |
| TabPFN-4 | 100,000 | 0.906 (0.889–0.923) | 0.085 | 0.1 min | 2 | Prior Labs API |
| TabPFN-4 | 300,000 | 0.908 (0.891–0.925) | 0.109 | 0.2 min | 6 | Prior Labs API |
| TabPFN-4 | 1,000,000 | 0.911 (0.894–0.928) | 0.130 | 0.4 min | 16 | Prior Labs API |
| TabPFN-4 | 10,000,000 | 0.918 (0.902–0.933) | 0.152 | 6.7 min | 328 | Prior Labs API |

<!-- RESULTS:END -->

The flights rows labelled "TabPFN-4, median" are a re-run of the same model and
data that returns the full predicted distribution; their mean equals the
"TabPFN-4" row exactly. More metrics per run (precision at the alert rate,
calibration, rare routes, rare drive models) are in
[`results/extra_metrics.csv`](results/extra_metrics.csv), and the raw per-run
records with server timings are in [`results/results.jsonl`](results/results.jsonl).

## Setup: how it was measured

* **Sizes**: nested random subsamples of one fixed pool per dataset
  (100k ⊂ 300k ⊂ 1M ⊂ 3M ⊂ 10M), so a bigger context always contains the smaller one.
  Every model and size is scored on the same test set from a *later* month.
* **Models**
  * **TabPFN-4** (`v4`, server checkpoint `tabpfn-v4-20261116`) via the Prior Labs
    API with `tabpfn-client==0.11.2`, at 100k / 300k / 1M / 10M.
  * **TabPFN-3.5** (`v3.5`) via the same API at 100k / 1M (its limit is 1.1M rows).
  * Both TabPFNs: `n_estimators=1`, categorical columns declared, everything else
    default. The TabPFN-4 report uses 4 estimators; 1 keeps the API cost 4× lower,
    so absolute TabPFN scores are conservative, but every run uses the same setting.
  * **LightGBM 4.7** at 100k / 300k / 1M / 3M / 10M.
    * *Default settings* (both datasets): 255 leaves, lr 0.05, ≤ 3000 rounds,
      early stopping on a random 5% of the training rows.
    * *Tuned* (hard drives): on hard drives the default setup stops after ~26 trees at
      10M (AUC 0.778), because log-loss early stopping on a 0.1%-positive class is
      dominated by healthy drives. We saw this and then added a fair baseline. For
      each size, the training rows from June 2026 (the last month of the training
      window) become a validation set, and 6 settings (`num_leaves` ∈ {15, 63, 255}
      × `min_child_samples` ∈ {100, 1000}) are tried with early stopping on
      average precision. The best one is refit on all rows of that size. The test month is
      never used for tuning. The tuned runs are the main baseline; the default ones
      are kept in the plots as a grey dashed reference.
* **Hardware**
  * TabPFN: Prior Labs' hosted GPUs. The API does not report the GPU type. We report the
    server's own `predict_s` and our wall-clock time, which includes uploading the
    training data from a home connection.
  * LightGBM: [Modal](https://modal.com) CPU containers, one per run, run in parallel.
    Default runs and tuned 100k: 16 physical cores, 32 GB RAM. Tuned 300k–10M: 8 physical
    cores, 16 GB RAM, because 16-core machines were not available at the time (LightGBM was
    set to 16 threads on those). The containers report their CPU model as "unknown".
    On flights, Modal and our laptop give the same predictions (identical
    at 100k, same MAE to 0.01 at 10M); only runtime differs. Laptop timings are kept in
    `results/local_lgbm/`.
* **Metrics**
  * Flights: MAE (95% CI by bootstrap over test flights) and RMSE, in minutes.
  * Hard drives: ROC AUC with a 95% CI by **bootstrapping whole drives** (a failing
    drive contributes up to 30 correlated rows, so resampling rows would
    overstate precision); PR-AUC; *failures caught at an alert rate*: the share of
    pre-failure drive-days among the top-scored x% of all drive-days. Healthy
    drive-days in the test set carry weight ×123, so every metric reflects the true
    0.082% base rate.
* **Leakage checks**
  * Flights: only features known at booking time (airline, origin, destination,
    scheduled times, scheduled duration, distance, date). No actual departure delay,
    taxi times or delay causes. Cancelled and diverted flights dropped.
  * Hard drives: label = drive reported failed within [day, day+29]. A one-month gap
    (July 2026) separates the last training labels from the test month. Warning signs
    build up gradually before a failure (54% of failing drives show reallocated
    sectors 10 days out vs 5% of the fleet), with no jump on the failure day itself.
* **Did TabPFN-4 really use all 10M rows?** The API reports the test rows but not how
  many training rows it used. Our account's `v4` limit is 10M rows and 20.5B cells,
  far above our 10M × 10 and 10M × 27 tables. Server predict time rose **~20–27×**
  from 1M to 10M (13 s → 343 s on flights, 16 s → 328 s on hard drives). We take
  that as the evidence; we cannot inspect the server.
* **Cost**: 4.99M API credits in total. The price per call grows with training rows up to
  ~1M and then stays flat, so a 10M call costs the same as a 1M call (~0.5–0.6M
  credits at `n_estimators=1`). That total includes ~1.11M credits lost to a bug of
  ours (a scoring crash after five paid calls, since fixed: predictions are now saved
  before scoring, and every run scores dummy predictions before calling the API).

## Reproduce

```bash
make setup                       # uv venv + pinned requirements
echo "<your key>" > tabpfn_key   # https://platform.priorlabs.ai/account/api-keys
make estimate                    # price every TabPFN call first; spends nothing
modal setup                      # only for the LightGBM baselines (or: make baselines-local)
make all                         # download → build → LightGBM → TabPFN → plots + this README
```

`make all` is resumable (finished runs are skipped). Sampling is seeded and
TabPFN uses a fixed `random_state` (re-running the 1M flights call gave identical
predictions). LightGBM can differ in the last digits with a different thread count.
Downloads: ~80 MB of flight data and ~7 GB of Backblaze ZIPs (5 GB as daily Parquet). Extra steps used for this write-up:

```bash
cd src
python run.py --datasets flights --models v4 --sizes 1000000 10000000 --reg-output main  # median rerun
modal run modal_lgbm.py --datasets backblaze --tuned                                     # tuned LightGBM
```

| File | What it does |
|---|---|
| `src/flights.py` | Downloads BTS monthly files, cleans them, builds the 10M pool + test month |
| `src/backblaze.py` | Streams daily CSVs out of the quarterly ZIPs to Parquet; DuckDB labels, 7-day change features, sampling |
| `src/run.py` | Runs every (dataset, model, size); metrics, bootstrap CIs, timings, credit log |
| `src/modal_lgbm.py` | LightGBM runs (default and tuned) on Modal, in parallel; scored locally with `run.py`'s code |
| `src/metrics_extra.py` | Extra metrics from saved predictions (drives caught 7 days ahead, rare routes, calibration…) |
| `src/significance.py` | Drive-level paired bootstrap: CIs for every metric and for differences between runs |
| `src/report.py` | Plots and the tables above |

## Limitations

* **One seed, one test month per dataset.** The CIs and paired tests cover which
  drives or flights landed in the test month, not retraining with other seeds or
  testing on other months.
* **The tuned LightGBM is noisy across sizes** (AUC 0.876, 0.854, 0.894, 0.877,
  0.876). Its validation month holds roughly 1/12 of each sample's failures: about 800
  at 10M, but under 10 at 100k, so the chosen settings vary from size to size. A
  heavier tuning setup (cross-validation over several months, class weights) might do
  better; we kept one simple, documented rule for all sizes.
* **TabPFN at `n_estimators=1`.** More estimators would likely raise every TabPFN
  number; we did not measure how much.
* **Flights**: we did not try a capped or log-transformed target, which is the
  obvious fix for the 10M outliers.
* **Hard drives**: a "failure" is what Backblaze records as one (drive removed for
  failing). Some drives die with no SMART warning; no model can catch those.

Data credits: US Bureau of Transportation Statistics, *Reporting Carrier On-Time
Performance*; Backblaze, *Hard Drive Data and Stats*
(https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).
