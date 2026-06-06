# CyberShield Model Threshold Summary And Project Analysis

## 1. Dataset And Objective

The project is trained using the GGY DNS-Tunnel-Datasets traffic groups:

- Benign traffic: `normal`, `wildcard`
- Attack traffic: `tunnel`, `unkownTunnel`, `crossEndPoint`

The main objective is to detect DNS tunneling, where DNS queries are misused to secretly transfer data through long, encoded, repetitive, or unusual DNS request patterns.

The project has two levels of detection:

1. Query-level detection: checks one DNS query/domain at a time.
2. Behavioral hybrid detection: checks a group/window of DNS traffic, usually 100 DNS events, and detects suspicious behavior patterns.

## 2. Query-Level Model

Current app files:

- XGBoost model: `xgboost_dns_classifier.joblib`
- Isolation Forest model: `isolation_forest_anomaly.joblib`
- Metadata: `dns_model_metadata.json`

### Query-Level Thresholds

| Item | Value | Meaning |
|---|---:|---|
| XGBoost threshold | `0.6685243248939514` | If XGBoost tunneling probability is greater than or equal to this value, the query is classified as DNS tunnel attack. |
| Isolation Forest threshold | `-0.14182023993702875` | If Isolation Forest decision score is lower than this value, the query is treated as anomalous. |

### Query-Level Decision Logic

The final query-level prediction is made by XGBoost.

```text
if xgboost_probability >= 0.6685243248939514:
    predicted_label = 1  # dns_tunnel_attack
else:
    predicted_label = 0  # benign
```

Isolation Forest is used as supporting anomaly evidence:

```text
if isolation_forest_score < -0.14182023993702875:
    anomaly_status = anomalous
else:
    anomaly_status = normal-like
```

So, in the current Streamlit app, XGBoost gives the final query label, while Isolation Forest helps explain whether the query also looks unusual compared with benign DNS traffic.

### Query-Level Features

The query-level model uses lexical/statistical DNS features such as:

- `query_len`
- `num_labels`
- `longest_label`
- `avg_label_len`
- `entropy`
- `digit_ratio`
- `unique_char_ratio`
- `subdomain_depth`
- `hex_ratio`
- `base32_ratio`
- `longest_consonant_run`
- `bigram_diversity`
- `trigram_diversity`

These features help identify tunnel-like DNS names, which often contain long encoded strings, high entropy, many digits, unusual subdomains, and abnormal character patterns.

## 3. Behavioral Hybrid Model

Current app files:

- Behavioral XGBoost model: `behavioral_xgboost.joblib`
- Behavioral Isolation Forest model: `behavioral_isolation_forest.joblib`
- Metadata: `behavior_model_metadata.json`

### Behavioral Thresholds

| Item | Value | Meaning |
|---|---:|---|
| Behavioral XGBoost threshold | `0.6980927586555481` | Stored threshold for behavioral XGBoost score. |
| Behavioral Isolation Forest threshold | `0.06107502007962229` | Stored threshold for behavioral anomaly score. |
| Behavioral hybrid threshold | `0.7312672481955486` | Final threshold used by the Streamlit app for behavioral classification. |
| Hybrid XGBoost weight | `0.8` | XGBoost contributes 80% to final hybrid score. |
| Hybrid Isolation Forest weight | `0.2` | Isolation Forest contributes 20% to final hybrid score. |
| Isolation Forest normalization minimum | `-0.23660603355873533` | Minimum value used for scaling anomaly score. |
| Isolation Forest normalization maximum | `0.15664130237244978` | Maximum value used for scaling anomaly score. |

### Behavioral Hybrid Decision Logic

The behavioral model takes a CSV where each row represents a 100-event DNS behavior window.

The app first computes:

```text
behavior_xgb_score = behavioral_xgboost_probability
raw_iso_score = isolation_forest.decision_function(window_features)
anomaly_score = -raw_iso_score
```

Then it normalizes the Isolation Forest anomaly score:

```text
behavior_if_score = (anomaly_score - iso_min) / (iso_max - iso_min)
behavior_if_score = clipped between 0 and 1
```

Then it creates the hybrid score:

```text
hybrid_score = (0.8 * behavior_xgb_score) + (0.2 * behavior_if_score)
```

Final behavioral prediction:

```text
if hybrid_score >= 0.7312672481955486:
    predicted_label = 1  # dns_tunnel_attack
else:
    predicted_label = 0  # benign
```

## 4. Behavioral Features

Behavioral Hybrid does not directly classify one raw query. It classifies a summarized window of DNS behavior.

Required input columns include:

- Query volume: `query_count`, `query_rate`
- Query uniqueness: `unique_query_count`, `unique_query_ratio`, `repeated_query_ratio`
- Subdomain behavior: `unique_subdomain_count`, `unique_subdomain_ratio`
- Timing behavior: `duration`, `mean_time_gap`, `std_time_gap`, `min_time_gap`, `max_time_gap`
- Length behavior: `mean_query_len`, `max_query_len`, `std_query_len`
- Entropy behavior: `mean_entropy`, `max_entropy`, `std_entropy`
- Digit and character behavior: `mean_digit_ratio`, `max_digit_ratio`, `mean_unique_char_ratio`, `max_unique_char_ratio`
- DNS record type behavior: `count_A`, `count_AAAA`, `count_CNAME`, `count_TXT`, `count_NULL`, `count_MX`, `count_SRV`
- Record ratios: `txt_ratio`, `cname_ratio`, `null_ratio`, `mx_ratio`, `srv_ratio`

These features are useful because DNS tunneling often produces many unique subdomains, long encoded queries, high entropy, abnormal TXT/NULL/MX/SRV usage, and unusual query rates.

## 5. How The Streamlit Project Works

### Query Analysis Page

1. User enters one DNS query.
2. App extracts query-level features.
3. XGBoost predicts DNS tunnel probability.
4. Isolation Forest calculates anomaly score.
5. App displays final label, probability, anomaly score, feature table, and SHAP/feature explanation.

### Batch Demo Page

1. User uploads a CSV containing raw DNS queries.
2. App reads the first column as query values.
3. Each query is passed through the query-level model.
4. App displays one prediction per query.
5. This page is best for showing many visible DNS query strings to a professor.

### Behavioral Analysis Page

1. User uploads a behavior-window CSV.
2. Each row must already contain engineered behavior features.
3. Behavioral XGBoost gives a tunneling probability.
4. Behavioral Isolation Forest gives an anomaly score.
5. The app combines both scores using 80/20 weighting.
6. The final hybrid score is compared with the behavioral hybrid threshold.
7. App displays total windows, normal windows, tunneling windows, accuracy if labels exist, and the final results table.

## 6. Important Demo Explanation

Use this sentence:

```text
The query-level model detects suspicious DNS names one by one, while the Behavioral Hybrid model detects DNS tunneling by analyzing the behavior pattern of many DNS queries together in a 100-event window.
```

## 7. Legacy Gated Hybrid Metadata

The project also contains an older/alternate gated hybrid setup:

- XGBoost model: `xgboost_dns_model.joblib`
- Isolation Forest model: `isolation_forest_dns_model.joblib`
- Metadata: `gated_hybrid_metadata.json`

Legacy thresholds:

| Item | Value |
|---|---:|
| Legacy XGBoost threshold | `0.33919915556907654` |
| Gated XGBoost low | `0.3` |
| Gated XGBoost high | `0.7` |
| Legacy Isolation Forest threshold | `0.05098048759188145` |

Legacy decision idea:

```text
if xgb_score <= 0.3:
    benign
elif xgb_score >= 0.7:
    attack
else:
    use Isolation Forest decision
```

This legacy model is not the main logic shown in the current Streamlit app. The current app uses the newer query model and the behavioral hybrid model.
