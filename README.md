# Freight Chartering AI — Phase-1 Prototype

A research prototype for freight forecasting and vessel/port feasibility screening.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
streamlit run app.py
```

## Data
- `data/raw/autonomous-metal-db.db`: original uploaded Kaggle SQLite dataset.
- `data/raw/bdi_raw.csv`: extracted BDI series used by the prototype.
- `database/freight_system.db`: project database with provenance, BDI observations, prototype vessel/port references, and saved scenarios.

## Important research note
The current BDI data is used for Phase-1 prototype development. Vessel and port constraint values are explicitly labeled prototype reference values and must be validated with authoritative sources before operational/research claims are made.
