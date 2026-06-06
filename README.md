# ML-Based DNS Tunneling Detection System

CyberShield is a Streamlit-based machine learning project for detecting suspicious DNS tunneling behavior from domain/query features and behavioral DNS traffic windows.

The project includes two detection flows:

- **Query Analysis:** classifies a single DNS query/domain using an XGBoost classifier and Isolation Forest anomaly evidence.
- **Behavioral Analysis:** classifies grouped DNS traffic windows using a weighted hybrid of behavioral XGBoost and Isolation Forest scores.
- **Batch Demo:** runs multiple DNS queries from a CSV for quick demonstration and review.

## Project Status

This repository contains the cleaned `hybrid_model_2` project files:

- Streamlit application UI
- Query-level model artifacts and metadata
- Behavioral hybrid model artifacts and metadata
- Feature extraction utilities
- Demo CSV files for query-level and behavioral testing
- Threshold and model behavior notes

Generated folders such as virtual environments, caches, and temporary project folders are intentionally excluded.

## Repository Structure

```text
.
├── core/
│   ├── config.py
│   ├── features.py
│   └── models.py
├── streamlit_app.py
├── requirements.txt
├── demo_queries.csv
├── USE_IN_BATCH_DEMO_raw_queries.csv
├── USE_IN_BEHAVIORAL_ANALYSIS_behavior_windows.csv
├── MODEL_THRESHOLD_SUMMARY_AND_ANALYSIS.md
├── *_metadata.json
└── *.joblib
```

## Models Included

### Query-Level Detection

- `xgboost_dns_classifier.joblib`
- `isolation_forest_anomaly.joblib`
- `dns_model_metadata.json`

The query-level model extracts lexical/statistical DNS features such as query length, label count, entropy, digit ratio, unique character ratio, subdomain depth, Base32/hex ratios, and n-gram diversity.

### Behavioral Hybrid Detection

- `behavioral_xgboost.joblib`
- `behavioral_isolation_forest.joblib`
- `behavior_model_metadata.json`

The behavioral model analyzes summarized DNS traffic windows, including query count, unique query ratio, repeated query ratio, query rate, entropy statistics, and DNS record-type ratios.

### Legacy Gated Hybrid Files

- `xgboost_dns_model.joblib`
- `isolation_forest_dns_model.joblib`
- `gated_hybrid_metadata.json`

These files are kept for compatibility with the older gated hybrid implementation in `core/models.py`.

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run The App

```bash
streamlit run streamlit_app.py
```

Then open the local Streamlit URL shown in the terminal.

## Demo Inputs

Use these files inside the app:

- `USE_IN_BATCH_DEMO_raw_queries.csv` for the Batch Demo page.
- `USE_IN_BEHAVIORAL_ANALYSIS_behavior_windows.csv` for the Behavioral Analysis page.
- `demo_queries.csv` for quick query examples.

## Notes

- The project is intended for defensive DNS tunneling detection and research.
- Model predictions should be validated with representative traffic before production use.
- The included artifacts are demo/research assets, not a replacement for network-level monitoring, logging, and incident response workflows.

## Reference

See [`MODEL_THRESHOLD_SUMMARY_AND_ANALYSIS.md`](MODEL_THRESHOLD_SUMMARY_AND_ANALYSIS.md) for model thresholds, decision logic, and feature explanations.

