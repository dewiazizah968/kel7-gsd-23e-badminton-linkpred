# Temporal Link Prediction on Badminton Singles Match Networks Using GraphSAGE

**Group 7 | Class 2023E**
**Course:** Graph Data Science (Graf Sains Data)
**Program:** B.Sc. Data Science, Faculty of Mathematics and Natural Sciences, Universitas Negeri Surabaya

## Team Members
- Dewi Isarotul Azizah
- Ayu Ghaniatur R.
- Erma Shafira Z.
- Citra Ardhia Intan N.
- Nabila ...

## Project Overview
This project builds player networks from international badminton singles matches
(Men's Singles and Women's Singles), enriched with player attributes from Wikidata.
We apply temporal link prediction to forecast which pairs of players will meet
in the next 30 days, using GraphSAGE and comparing it with Common Neighbors,
Logistic Regression, and an Activity Baseline.

> Status: proposal stage. This README will be updated as the project progresses.

## Repository Structure
- `[GRAFSADA]_akuisisi&cleaning.ipynb` - data acquisition and cleaning
- `[GRAFSADA]_EDA.ipynb` - exploratory network analysis
- `hasil_pemrosesan_wikidata/` - processed Wikidata results
- `figures_eda/` - EDA figures
- `ringkasan_eda.csv` - EDA summary

## Installation
```bash
pip install -r requirements.txt
```