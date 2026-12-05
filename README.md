# Temporal Link Prediction on Badminton Men's Singles Match Networks Using GraphSAGE

**Group 7 | Class 2023E**
**Course:** Graph Data Science (Graf Sains Data)
**Program:** B.Sc. Data Science, Faculty of Mathematics and Natural Sciences, Universitas Negeri Surabaya

## Team Members
- Dewi Isarotul Azizah (230315541069)
- Ayu Ghaniatur R. (23031554178)
- Erma Shafira Z. (23031554012)
- Citra Ardhia Intan N. (230315541289)
- Faiq Nabila Putri (23031554135)

## Project Overview
This project builds a player network from international badminton **Men's Singles (MS)** matches
(BWF match data, Kaggle), enriched with player attributes from Wikidata (birth year, height, handedness, country).
We apply temporal link prediction to forecast which pairs of players will meet in the next 30 days, using
GraphSAGE and comparing it with Common Neighbors, Logistic Regression, and an Activity Baseline.

> Status: data acquisition and EDA completed; modelling (link prediction) in progress.

### Revision notes
- Scope reduced to a single discipline: Men's Singles only (Women's Singles removed).
- Wikidata player discovery no longer relies on a single keyword. Players are collected via the occupation
  *badminton player* (including subclasses), the sport *badminton*, and keyword search over item descriptions in
  many languages (e.g. "badminton player", "pemain bulutangkis", "pemain bulu tangkis", "badmintonspiller", 羽毛球运动员).
  Candidates are verified by Wikidata properties or by multilingual descriptions, and female items are excluded.

## Repository Structure
- `notebooks/[GRAFSADA]_akuisisi&cleaning.ipynb` - data acquisition (Wikidata scraping) and cleaning
- `notebooks/[GRAFSADA]_EDA.ipynb` - exploratory network analysis
- `hasil_pemrosesan_wikidata/` - processed data (matches, nodes, edges) and manual-review files
- `figures_eda/` - EDA figures
- `ringkasan_eda.csv` - EDA summary

## Workflow
1. Run `[GRAFSADA]_akuisisi&cleaning.ipynb` (Colab recommended). It downloads the Kaggle data, scrapes Wikidata,
   and produces `hasil_pemrosesan_wikidata.zip` (matches, nodes, edges, and review files).
2. Run `[GRAFSADA]_EDA.ipynb` with that zip to produce the figures and `ringkasan_eda.csv`.

## Installation
```bash
pip install -r requirements.txt
```