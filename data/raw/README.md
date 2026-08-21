# Raw data folder

Download the **Football Events** dataset from Kaggle and place the CSVs here:

- Dataset page: https://www.kaggle.com/datasets/secareanualin/football-events
- Files needed: `events.csv`, `ginf.csv`

## Option 1 — Kaggle CLI
```bash
pip install kaggle
kaggle datasets download -d secareanualin/football-events -p data/raw --unzip
```
(Requires a Kaggle API token — see https://www.kaggle.com/docs/api)

## Option 2 — Manual download
1. Go to the dataset page above and click "Download".
2. Unzip the archive.
3. Copy `events.csv` and `ginf.csv` into this folder.

These CSVs are intentionally excluded from git via `.gitignore` — the dataset is
several hundred MB and is licensed for redistribution via Kaggle, not this repo.
