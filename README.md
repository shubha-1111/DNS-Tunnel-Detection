# 🛡️ CyberShield
### ML-Based DNS Tunneling Detection System


CyberShield is a security analytics platform that detects DNS tunneling activity through a layered combination of machine learning classification, anomaly detection, and behavioral traffic analysis.

DNS tunneling is a widely used adversarial technique to establish covert communication channels and exfiltrate data while evading traditional network security controls. CyberShield addresses this by analyzing DNS query characteristics and behavioral traffic patterns to distinguish legitimate activity from potential threats — presented through an interactive web dashboard.

---

## 🚀 Key Capabilities

### 🔍 Query-Level Analysis
Evaluates individual DNS queries using a trained XGBoost classifier to determine whether observed activity is benign or indicative of tunneling behavior. Extracts lexical and statistical features including:
- Query length, label count, subdomain depth
- Shannon entropy, digit ratio, unique character ratio
- Base32/hex encoding ratios, n-gram diversity

### 📊 Behavioral Detection
Analyzes DNS traffic windows across time for pattern-based anomaly detection including:
- Query frequency and rate irregularities
- Unique vs. repeated query ratios
- Entropy statistics across traffic sessions
- DNS record-type distribution anomalies

### 🧠 Hybrid Detection Architecture

| Component | Role |
|---|---|
| XGBoost Classifier | Supervised classification of query features |
| Isolation Forest | Unsupervised anomaly scoring |
| Behavioral Engine | Time-window pattern analysis |
| Gated Hybrid Fusion | Combined scoring for final verdict |

This layered approach improves resilience against both known tunneling tools and novel evasion techniques.

---

## 🖥️ Dashboard Features

The Streamlit-based interface provides:
- **Query Analysis** — single domain threat scoring with feature breakdown
- **Behavioral Analysis** — traffic window classification with anomaly overlay
- **Batch Demo** — bulk DNS query evaluation from CSV input
- **Model Explainability** — feature importance and detection rationale
- **Security Visualizations** — threat score distribution and traffic insights

---

## 🗂️ Repository Structure

```
.
├── core/
│   ├── config.py              # Threshold and path configuration
│   ├── features.py            # Feature extraction pipeline
│   └── models.py              # Model loading and inference logic
├── streamlit_app.py           # Main dashboard application
├── requirements.txt
├── demo_queries.csv
├── USE_IN_BATCH_DEMO_raw_queries.csv
├── USE_IN_BEHAVIORAL_ANALYSIS_behavior_windows.csv
├── MODEL_THRESHOLD_SUMMARY_AND_ANALYSIS.md
├── *_metadata.json            # Model configuration and thresholds
└── *.joblib                   # Serialized model artifacts
```

---

## 🧰 Technology Stack

| Layer | Tools |
|---|---|
| Language | Python 3.8+ |
| ML Models | XGBoost, Scikit-Learn, Isolation Forest |
| Data Processing | Pandas, NumPy |
| Web Interface | Streamlit |
| Serialization | Joblib |

---

## ⚙️ Installation & Setup

```bash
# Clone the repository
git clone https://github.com/shubha-1111/DNS-Tunnel-Detection.git
cd DNS-Tunnel-Detection

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # Mac/Linux
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Launch the dashboard
streamlit run streamlit_app.py
```

---

## 🧪 Demo Inputs

| File | Use In |
|---|---|
| `demo_queries.csv` | Query Analysis page |
| `USE_IN_BATCH_DEMO_raw_queries.csv` | Batch Demo page |
| `USE_IN_BEHAVIORAL_ANALYSIS_behavior_windows.csv` | Behavioral Analysis page |

---

## 📌 Applications

- Security Operations Centers (SOC)
- Network Traffic Monitoring & Threat Hunting
- DNS Exfiltration Research
- Cybersecurity Academic Projects
- Defensive ML Systems

---

## 📄 Reference

See [`MODEL_THRESHOLD_SUMMARY_AND_ANALYSIS.md`](MODEL_THRESHOLD_SUMMARY_AND_ANALYSIS.md) for detailed model thresholds, decision logic, and feature explanations.

---

## ⚠️ Disclaimer

This project is intended for educational, research, and defensive cybersecurity purposes only. Users are responsible for ensuring compliance with applicable laws, regulations, and organizational policies.

---


