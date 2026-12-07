# Temporal Link Prediction on Badminton Men's Singles Match Networks Using GraphSAGE

Final project for **Graph Data Science (Graf Sains Data)** — B.Sc. Data Science, Faculty of Mathematics and Natural Sciences, Universitas Negeri Surabaya.

## Overview
This project builds a player network from international badminton **Men's Singles (MS)** matches (BWF match data from Kaggle), enriched with player attributes from Wikidata (birth year, height, handedness, country). The task is **temporal link prediction**: given the match history up to a monthly cutoff, predict which pairs of active players will meet in a match within the next **30 days**.

- **Graph:** undirected, one node per player, one edge per pair of players who have met.
- **Dataset construction:** monthly cutoffs, active players (at least one match in the previous 365 days), and 30-day labels, so no future information leaks into the features.
- **Model:** 2-layer **GraphSAGE** (mean aggregator) with an MLP link decoder.
- **Baseline:** **Logistic Regression** on the same pair features, evaluated on the same candidate pairs.
- **Main metric:** Average Precision, computed per cutoff and averaged (the data are highly imbalanced).

## Team — Group 7, Class 2023E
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
├── src/
│   ├── config.py          # ALL shared constants (cutoffs, split, horizon, feature names, seed)
│   ├── data.py            # load_data, history/active/positive helpers, cutoff table, sampled pairs
│   ├── dataset.py         # CONTRACT for the temporal dataset (build_cutoff) — owner: Coder A
│   └── evaluate.py        # the ONE evaluation function used by both models
├── tests/                 # pytest: data sanity, no-leakage checks, evaluation
├── notebooks/
│   ├── [GRAFSADA]_akuisisi&cleaning.ipynb   # Kaggle download, Wikidata scraping, cleaning (do NOT re-run)
│   ├── [GRAFSADA]_EDA.ipynb                 # exploratory network analysis
│   ├── 03_dataset.ipynb                     # temporal dataset (cutoffs, node and pair features)
│   ├── 04_graphsage.ipynb                   # GraphSAGE training
│   └── 05_baseline_eval.ipynb               # Logistic Regression baseline + shared evaluation
├── hasil_pemrosesan_wikidata/               # processed data (committed; output of the acquisition notebook)
│   ├── matches_clean.csv · nodes_players.csv · edges_unique.csv
│   └── review_*.csv                         # name-matching files for manual review
├── figures_eda/ · ringkasan_eda.csv         # EDA outputs
├── requirements.txt
└── README.md
```

## Data
- **Matches:** [BWF Match Data (Jan 2007 – Jul 2026)](https://www.kaggle.com/datasets/sahilmotyar/bwf-match-data-jan-2007-to-july-2026) on Kaggle. Only Men's Singles is used.
- **Player attributes:** Wikidata (CC0), scraped on 4 December 2026 with SPARQL and the entity search API. The BWF website is not scraped.

After cleaning (54 duplicate rows removed): **28,216 matches, 2,991 players, 19,629 unique player pairs**. 65.6% of players are matched to a Wikidata entity.

Wikidata players are not found through a single keyword. They are collected through the occupation *badminton player* and the sport *badminton*, plus keyword search over entity descriptions in several languages (e.g. "badminton player", "pemain bulutangkis", "pemain bulu tangkis", "badmintonspiller", 羽毛球运动员), and a final name search for unmatched players. Candidates are accepted only if they carry a badminton property or a matching description, and female entities are excluded. Names that match more than one entity are not merged automatically; they are listed in `review_*.csv`.

**Modelling graph:** one known duplicate is merged when loading with `load_data(merge=True)` (`MERGE_NODES` in `src/config.py`), giving **2,990 players**. The EDA uses `merge=False` so its numbers match the proposal (2,991).

## Getting started
**Everyone works in Google Colab or locally; the processed data are already in the repo, so nobody needs to scrape or download anything.**

Colab: open any notebook from GitHub (File → Open notebook → GitHub). The first cell clones the repo automatically. Install PyG once per session in notebooks 04: `!pip install torch_geometric` (Colab already has `torch`).

Local:
```bash
git clone https://github.com/dewiazizah968/kel7-gsd-23e-badminton-linkpred.git
cd kel7-gsd-23e-badminton-linkpred
pip install -r requirements.txt
python -m pytest -q          # should be green before you start
jupyter notebook notebooks/
```
The acquisition notebook (`akuisisi&cleaning`) is only needed to regenerate the data from scratch (slow, needs Kaggle credentials). The result is already committed.

## Rules that keep the experiment valid
1. **No leakage.** Never build a graph or feature at cutoff `t` from `edges_unique.csv` (it contains matches up to July 2026). Use `src.data.history(m, t)` / `history_edges(m, t)`. Labels come only from `(t, t + 30 days]`.
2. **Same setup for both models.** Constants come from `src/config.py`; do not redefine them in notebooks. Same pair features, same 1:1 negative sampling for training, same candidate pairs for validation/test.
3. **One evaluation function.** Score with `src.evaluate.evaluate` (AP per cutoff averaged; threshold for P/R/F1 chosen on validation).
4. **Standardise with train statistics only** (log1p, then mean/std from the train cutoffs; median age from train).
5. **Seeds.** Use `SEED` from `src/config.py`. Sampling must be deterministic across runs (`pytest` checks this for the EDA sampler).

## Data contract (what notebooks 04 and 05 expect from 03)
`src.dataset.build_cutoff(m, n, t)` returns, for one cutoff: `nodes` (active players with the 6 node features), `edges` (history graph with `match_count`), and `pairs` (all candidate pairs with `label` and the 5 pair features). Full definition: docstring of `src/dataset.py`. Until it is ready, `src.data.contoh_pasangan` gives sampled pairs with the same pair-feature names.

## Team workflow
- One branch per person off `main` (`feat/<topic>`), small pull requests, at least one reviewer.
- Do not commit large artefacts (`dataset_temporal/`, `checkpoints/`, `*.zip` are git-ignored); share them through Drive.
- Line endings are normalised by `.gitattributes`. On Windows run `git config core.autocrlf input`.
- Before moving to the next stage, attach a screenshot of the output that proves the previous one works (see the checklist at the top of each notebook).

## Status
- [x] Proposal
- [x] Data acquisition and cleaning
- [x] Exploratory network analysis (interpretation still to be written)
- [x] Repo setup: shared config, data loader, evaluation function, tests
- [ ] Temporal dataset construction (cutoffs, node and pair features) — `03_dataset`
- [ ] GraphSAGE training — `04_graphsage`
- [ ] Logistic Regression baseline — `05_baseline_eval`
- [ ] Evaluation and analysis
- [ ] Progress report, final report and slides
