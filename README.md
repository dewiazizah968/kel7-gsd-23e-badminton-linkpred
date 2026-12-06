# Temporal Link Prediction on Badminton Men's Singles Match Networks Using GraphSAGE

Final project for **Graph Data Science (Graf Sains Data)** — B.Sc. Data Science, Faculty of Mathematics and Natural Sciences, Universitas Negeri Surabaya.

## Overview
This project builds a player network from international badminton **Men's Singles (MS)** matches (BWF match data from Kaggle), enriched with player attributes from Wikidata (birth year, height, handedness, country). The task is **temporal link prediction**: given the match history up to a monthly cutoff, predict which pairs of active players will meet in a match within the next **30 days**.

- **Graph:** undirected, one node per player, one edge per pair of players who have met.
- **Dataset construction:** monthly cutoffs, active players (at least one match in the previous 365 days), and 30-day labels, so no future information leaks into the features.
- **Model:** 2-layer **GraphSAGE** (mean aggregator) with an MLP link decoder.
- **Baseline:** **Logistic Regression** on the same pair features, evaluated on the same candidate pairs.
- **Main metric:** Average Precision (the data are highly imbalanced).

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
├── notebooks/
│   ├── [GRAFSADA]_akuisisi&cleaning.ipynb   # Kaggle download, Wikidata scraping, cleaning
│   └── [GRAFSADA]_EDA.ipynb                 # exploratory network analysis
├── hasil_pemrosesan_wikidata/               # processed data (output of the acquisition notebook)
│   ├── matches_clean.csv                    # cleaned MS matches
│   ├── nodes_players.csv                    # one row per player, with Wikidata attributes
│   ├── edges_unique.csv                     # unique player pairs with match counts
│   └── review_*.csv                         # name-matching files for manual review
├── figures_eda/                             # EDA figures
├── ringkasan_eda.csv                        # EDA summary statistics
├── requirements.txt
└── README.md
```

## Data
- **Matches:** [BWF Match Data (Jan 2007 – Jul 2026)](https://www.kaggle.com/datasets/sahilmotyar/bwf-match-data-jan-2007-to-july-2026) on Kaggle. Only Men's Singles is used.
- **Player attributes:** Wikidata (CC0), scraped on 4 December 2026 with SPARQL and the entity search API. The BWF website is not scraped.

After cleaning (54 duplicate rows removed): **28,216 matches, 2,991 players, 19,629 unique player pairs**. 65.6% of players are matched to a Wikidata entity.

Wikidata players are not found through a single keyword. They are collected through the occupation *badminton player* and the sport *badminton*, plus keyword search over entity descriptions in several languages (e.g. "badminton player", "pemain bulutangkis", "pemain bulu tangkis", "badmintonspiller", 羽毛球运动员), and a final name search for unmatched players. Candidates are accepted only if they carry a badminton property or a matching description, and female entities are excluded. Names that match more than one entity are not merged automatically; they are listed in `review_*.csv`.

The raw Kaggle files and scraping caches are not stored in this repository. They are recreated by the acquisition notebook.

## Getting started
```bash
git clone https://github.com/dewiazizah968/kel7-gsd-23e-badminton-linkpred.git
cd kel7-gsd-23e-badminton-linkpred
pip install -r requirements.txt
jupyter notebook notebooks/
```
The notebooks also run in Google Colab, which is recommended for the scraping step.

## Running the notebooks
1. Run `notebooks/[GRAFSADA]_akuisisi&cleaning.ipynb`. It downloads the Kaggle data, scrapes Wikidata, and writes `hasil_pemrosesan_wikidata.zip` (matches, nodes, edges, and review files). Scraping can take a long time; responses are cached, so the notebook can be stopped and run again.
2. Put `hasil_pemrosesan_wikidata.zip` in the working folder (or upload it to Colab) and run `notebooks/[GRAFSADA]_EDA.ipynb`. It produces the figures and `ringkasan_eda.csv`.

## Status
- [x] Proposal
- [x] Data acquisition and cleaning
- [x] Exploratory network analysis
- [ ] Temporal dataset construction (cutoffs, node and pair features)
- [ ] GraphSAGE training
- [ ] Logistic Regression baseline
- [ ] Evaluation and analysis
- [ ] Report and slides
