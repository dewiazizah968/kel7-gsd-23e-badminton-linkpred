# Temporal Link Prediction on Badminton Men's Singles Match Networks Using GraphSAGE

Final project for **Graph Data Science (Graf Sains Data)**, B.Sc. Data Science, Faculty of Mathematics and Natural Sciences, Universitas Negeri Surabaya (2026/2027 odd semester).

## Overview

This project builds a player network from international badminton **Men's Singles (MS)** matches (BWF match data from Kaggle) and enriches it with player attributes that we scraped ourselves from Wikidata (birth year, height, handedness, country). The task is **temporal link prediction**: given the match history up to a monthly cutoff, predict which pairs of active players will meet in a match within the next **30 days**.

- **Graph:** undirected, one node per player, one edge per pair of players who have met.
- **Dataset construction:** monthly cutoffs, active players (at least one match in the previous 365 days), and 30-day labels. Features and graph at cutoff `t` use only matches up to `t`, so no future information leaks in.
- **Model:** 2-layer **GraphSAGE** (mean aggregator) with an MLP link decoder that also receives the pair features.
- **Baseline:** **Logistic Regression** on the same pair features, scored on exactly the same candidate pairs.
- **Main metric:** Average Precision (AP), computed per cutoff and averaged, because the labels are extremely imbalanced.

## Key results

Chronological split by cutoff date. Test = 10 monthly cutoffs with at least one positive (Jul 2025 – May 2026), 1,489 positive pairs.

| Metric (test) | Logistic Regression | GraphSAGE |
|---|---|---|
| AP, mean of 5 seeds ± SD | 0.0240 ± 0.0015 | **0.0389 ± 0.0036** |
| ROC-AUC, mean of 5 seeds | 0.777 | **0.869** |
| AP, main seed (42) | 0.0248 | **0.0334** |
| Precision@50 (mean over cutoffs) | 0.066 | **0.080** |
| AP on first-time meetings (924 positives) | 0.0033 | **0.0166** |
| AP on repeat meetings (565 positives) | 0.0528 | **0.0642** |
| Recall@1000 among never-met pairs | 0.040 | **0.183** |

How to read these numbers:

- Only about 0.2% of candidate pairs are positive, so a random ranking scores an AP of roughly 0.002. Both models are far above that, but the absolute AP values are small. Always compare them with the random level, not with 1.0.
- With the main seed, GraphSAGE has a higher AP than Logistic Regression in 10 of 10 test cutoffs (mean difference +0.0086, 95% bootstrap CI [+0.0046, +0.0133], Wilcoxon p = 0.002). Across 5 seeds, the lowest GraphSAGE test AP (0.0334) is still above the highest Logistic Regression test AP (0.0255). On validation (only 5 cutoffs) the smallest possible Wilcoxon p-value is 0.0625, so that test cannot reach significance by construction.
- 62% of the test positives are **first-time meetings**. Logistic Regression relies almost entirely on meeting history, so at its best-F1 threshold it flags none of them. GraphSAGE is the only model with useful signal there, which is where most of its advantage comes from.
- Practical ceiling: on the last test cutoff (2026-05-31), none of the 50 highest-scored pairs actually met within 30 days. See `figures_eval/contoh_prediksi_teratas.csv` and the limitations below.

Best GraphSAGE configuration (selected by validation AP): learning rate 0.001, hidden size 64. The other three configurations are close (validation AP 0.033 to 0.036), so the choice is not sharp. See `figures_eval/perbandingan_tuning.csv`.

## Team: Group 7, Class 2023E

| Name | Student ID |
|---|---|
| Dewi Isarotul Azizah | 23031554069 |
| Ayu Ghaniatur R. | 23031554178 |
| Erma Shafira Z. | 23031554012 |
| Citra Ardhia Intan N. | 23031554129 |
| Faiq Nabila Putri | 23031554135 |

## Repository structure

```
kel7-gsd-23e-badminton-linkpred/
├── notebooks/
│   ├── 01_akuisisi_cleaning.ipynb   # Kaggle download, Wikidata scraping, name matching, cleaning (Colab; do NOT re-run)
│   ├── 02_eda.ipynb                 # exploratory network analysis with interpretations
│   ├── 03_dataset.ipynb             # temporal dataset: cutoffs, node/pair features, preprocessing, saving
│   ├── 04_graphsage.ipynb           # GraphSAGE training, tuning (4 configs), multi-seed
│   ├── 05_baseline_eval.ipynb       # Logistic Regression baseline, shared evaluation, error analysis, multi-seed
│   └── 06_perbandingan.ipynb        # model comparison: paired tests, pair types, Precision/Recall@K
├── src/
│   ├── config.py                    # ALL shared constants (cutoffs, split, horizon, feature names, seed)
│   ├── data.py                      # load_data, history/active/positive helpers, cutoff table
│   ├── dataset.py                   # build_cutoff: history graph, node features, candidate pairs, labels
│   ├── features.py                  # pair features
│   ├── preprocessing.py             # log1p + standardisation with TRAIN statistics, median-age imputation
│   ├── build_temporal.py            # builds and saves every monthly snapshot (python -m src.build_temporal)
│   ├── model.py                     # GraphSAGE encoder and MLP link decoder
│   ├── evaluate.py                  # the ONE evaluation function used by both models
│   └── compare.py                   # paired tests, pair-type breakdown, Precision/Recall@K
├── tests/                           # pytest: data sanity, no-leakage checks, preprocessing, comparison
├── hasil_pemrosesan_wikidata/       # processed data (committed output of notebook 01)
│   ├── matches_clean.csv · nodes_players.csv · edges_unique.csv
│   └── review_*.csv                 # name-matching files for manual review
├── figures_eda/ · ringkasan_eda.csv # EDA outputs
├── figures_graphsage/               # loss and validation-AP curves for each configuration
├── figures_eval/                    # comparison tables and figures (PR curve, AP per cutoff, Recall@K, ...)
├── results_graphsage/               # training histories, configuration table, multi-seed results
├── requirements.txt
└── README.md
```

Git-ignored (regenerated by the notebooks, too large for the repository): `dataset_temporal/`, `checkpoints/`, `*.pt`, and the per-pair score files `results_graphsage/*_validation.csv`, `*_test.csv`, `*_best.csv`.

## Data

- **Matches:** [BWF Match Data (Jan 2007 – Jul 2026)](https://www.kaggle.com/datasets/sahilmotyar/bwf-match-data-jan-2007-to-july-2026) on Kaggle. Only Men's Singles is used.
- **Player attributes:** Wikidata (CC0), scraped on 4 December 2026 with SPARQL and the entity search API. The BWF website is not scraped.

After cleaning (54 duplicate rows removed): **28,216 matches, 2,991 players, 19,629 unique player pairs**. 65.6% of players are matched to a Wikidata entity. Attribute coverage is partial (birth year 55%, height 20%, handedness 16%), and missing values are concentrated among players who rarely compete. Only age is used as a model feature.

Wikidata players are not found through a single keyword. They are collected through the occupation *badminton player* and the sport *badminton*, plus keyword search over entity descriptions in several languages (for example "badminton player", "pemain bulutangkis", "pemain bulu tangkis", "badmintonspiller", 羽毛球运动员), and a final name search for unmatched players. Candidates are accepted only if they carry a badminton property or a matching description, and female entities are excluded. Names that match more than one entity are not merged automatically; they are listed in `review_*.csv`.

**Modelling graph:** one known duplicate player is merged when loading with `load_data(merge=True)` (`MERGE_NODES` in `src/config.py`), giving **2,990 players**. The EDA uses `merge=False`, so its numbers (2,991 players) match the proposal.

### Our own dataset

The scraped, cleaned and archived player table (`nodes_players.csv`) and the cleaned match table are a new dataset built by the team: scraping, name matching with a manual-review trail, cleaning, and archiving in the repository. The topic also falls under Unesa's Sport Science focus.

## Experimental design

| Item | Setting |
|---|---|
| Cutoffs | monthly, 2023-01-31 to 2026-05-31 (41 cutoffs) |
| Split | train 24 cutoffs (to Dec 2024), validation 6 (Jan–Jun 2025), test 11 (Jul 2025–May 2026) |
| Cutoffs used | 23 / 5 / 10: three cutoffs (around April) have no positive pair and are skipped |
| Positives | 2,810 train, 541 validation, 1,489 test |
| Candidates | all unordered pairs of active players, roughly 37k to 67k per cutoff; negative:positive median about 400 to 470 : 1 |
| Label | the pair meets in (t, t + 30 days] |
| Node features (6) | degree, total matches, win rate, average opponent degree, age at cutoff, age missing |
| Pair features (5) | match count, days since last meeting, absolute win-rate difference, same home country, home country unknown |
| GraphSAGE | Linear 6→hidden, 2 × SAGEConv (mean), dropout 0.3; decoder on `[abs(h_A − h_B) ‖ h_A * h_B ‖ pair features]` → Linear → Linear → logit |
| Training | BCEWithLogits, Adam, 1:1 negative sampling re-drawn every epoch; validation and test score all candidates |
| Tuning | lr ∈ {0.01, 0.001} × hidden ∈ {64, 32}, best epoch and model chosen by validation AP |
| Seeds | main seed 42; 5 seeds (42–46) for stability |

## Getting started

The processed data are already in the repo, so nobody needs to scrape or download anything.

**Colab:** open any notebook from GitHub (File → Open notebook → GitHub). The first cell clones the repo automatically. In notebook 04, install PyG once per session with `!pip install torch_geometric` (Colab already has `torch`).

**Local:**

```bash
git clone https://github.com/dewiazizah968/kel7-gsd-23e-badminton-linkpred.git
cd kel7-gsd-23e-badminton-linkpred
pip install -r requirements.txt
pip install notebook          # or open the notebooks in VS Code
python -m pytest -q           # 33 tests, should be green (about 30 seconds)
jupyter notebook notebooks/
```

### Reproducing the results (run in this order)

1. `notebooks/01_akuisisi_cleaning.ipynb`: only to regenerate the data from scratch (slow, needs Kaggle credentials and the Wikidata endpoint). The result is already committed in `hasil_pemrosesan_wikidata/`.
2. `notebooks/02_eda.ipynb`: EDA, writes `figures_eda/` and `ringkasan_eda.csv`.
3. `python -m src.build_temporal` (or part B of `notebooks/03_dataset.ipynb`): builds `dataset_temporal/` (git-ignored). The script checks that the positive counts match 2,810 / 541 / 1,489.
4. `notebooks/04_graphsage.ipynb`: trains GraphSAGE. Set `MODE = "lengkap"` to train all four configurations; the last section runs the 5 seeds. Writes `checkpoints/` and `results_graphsage/`.
5. `notebooks/05_baseline_eval.ipynb`: Logistic Regression and the shared evaluation. Writes `checkpoints/logreg_scores_*.parquet` and `figures_eval/`.
6. `notebooks/06_perbandingan.ipynb`: needs the score files from steps 4 and 5, so run those first.

## Rules that keep the experiment valid

1. **No leakage.** Never build a graph or feature at cutoff `t` from `edges_unique.csv` (it contains matches up to July 2026). Use `src.data.history(m, t)` / `history_edges(m, t)`. Labels come only from `(t, t + 30 days]`.
2. **Same setup for both models.** Constants come from `src/config.py`; do not redefine them in notebooks. Same pair features, same 1:1 negative sampling for training, same candidate pairs for validation and test.
3. **One evaluation function.** Score with `src.evaluate.evaluate` (AP per cutoff, averaged; threshold for precision/recall/F1 chosen on validation).
4. **Standardise with train statistics only** (log1p, then mean and standard deviation from the train cutoffs; median age from train).
5. **Seeds.** Use `SEED` from `src/config.py`. Sampling must be deterministic across runs.

## Limitations

- **Unreachable positives.** About 17% (train), 8% (validation) and 12% (test) of positive pairs involve a player who was not active in the previous 365 days (new players, or players returning after a long break). They are not candidates, so no model can predict them and the maximum recall is below 100%.
- **Negative label does not mean "cannot meet".** A negative pair may simply have met in a tournament that is missing from the data.
- **Tournament calendar drives the labels.** The number of positives per cutoff swings from 0 to about 290 depending on which tournaments fall in the next 30 days. The model does not see the tournament calendar or draws.
- **Small test set.** Only 10 test cutoffs, so differences should be read together with the confidence intervals and the multi-seed spread.
- **Weak top of the ranking.** Precision at the very top of the list is low (Precision@50 is about 0.08), so the model is better used to rank candidates than to name individual future matches.
- **Incomplete Wikidata attributes.** Missingness is not random. In Logistic Regression the `home_country_unknown` flag has a large negative weight (odds ratio 0.44) and partly acts as a shortcut for "rarely plays".
- **One discipline only** (Men's Singles), as agreed after the proposal revision.

## Team workflow

- One branch per task off `main` (`feat/<topic>`), small pull requests, at least one reviewer.
- Do not commit large artefacts (`dataset_temporal/`, `checkpoints/`, per-pair score CSVs, `*.zip`); share them through Drive.
- Line endings are normalised by `.gitattributes`. On Windows run `git config core.autocrlf input`.

## Status

- [x] Proposal
- [x] Data acquisition and cleaning (own scraped dataset)
- [x] Exploratory network analysis, with interpretations
- [x] Repo setup: shared config, data loader, evaluation function, tests
- [x] Temporal dataset construction (cutoffs, node and pair features, preprocessing): `03_dataset`
- [x] GraphSAGE training, tuning and multi-seed: `04_graphsage`
- [x] Logistic Regression baseline and shared evaluation: `05_baseline_eval`
- [x] Model comparison: `06_perbandingan`
- [x] Final report, slides, and the Generative/Agentic AI usage statement form