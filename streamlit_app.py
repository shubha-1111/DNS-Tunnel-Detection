import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.express as px
from core.features import extract_features, normalize_query

# Handle SHAP gracefully
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="CyberShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CSS STYLING ---
def apply_neon_theme():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');

        :root {
            --bg-main: #050914;
            --bg-sidebar: #07111d;
            --bg-card: #0d1828;
            --bg-card-soft: rgba(13, 24, 40, 0.78);
            --cyan: #1fe7ff;
            --blue: #4a8cff;
            --green: #00f5a0;
            --red: #ff4d6d;
            --amber: #f59e0b;
            --text-main: #f8fbff;
            --text-dim: #94a3b8;
            --border: rgba(31, 231, 255, 0.15);
            --shadow: 0 24px 80px rgba(0, 0, 0, 0.36);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(31, 231, 255, 0.09), transparent 30%),
                radial-gradient(circle at top right, rgba(74, 140, 255, 0.1), transparent 28%),
                linear-gradient(180deg, #040913 0%, #070d18 38%, #09101d 100%);
            color: var(--text-main);
        }

        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.4rem;
            width: min(1180px, calc(100vw - 72px));
            max-width: 1180px;
            margin: 0 auto !important;
        }

        .main .block-container,
        section.main > div {
            margin-left: auto !important;
            margin-right: auto !important;
        }

        [data-testid="stSidebar"] {
            display: none !important;
        }

        [data-testid="stSidebarContent"] {
            display: none !important;
        }

        [data-testid="collapsedControl"] {
            display: none !important;
        }

        [data-testid="collapsedControl"] {
            display: flex !important;
            visibility: visible !important;
            opacity: 1 !important;
            border-radius: 999px;
            background: rgba(10, 19, 32, 0.92);
            border: 1px solid var(--border);
            box-shadow: 0 12px 34px rgba(0, 0, 0, 0.35);
        }

        [data-testid="collapsedControl"] svg {
            fill: var(--cyan);
        }

        header {
            height: 0 !important;
            background: transparent !important;
        }

        [data-testid="stHeader"] {
            background: transparent !important;
            border: none !important;
        }

        [data-testid="stToolbar"], #MainMenu, footer {
            visibility: hidden;
            height: 0;
            position: fixed;
        }

        h1, h2, h3, h4, p, button, label, input, textarea {
            font-family: 'Inter', sans-serif !important;
        }

        .mono {
            font-family: 'JetBrains Mono', monospace !important;
        }

        .neon-header {
            background:
                radial-gradient(circle at top left, rgba(31, 231, 255, 0.12), transparent 26%),
                linear-gradient(145deg, rgba(12, 24, 40, 0.96) 0%, rgba(9, 18, 31, 0.92) 100%);
            border: 1px solid rgba(31, 231, 255, 0.18);
            border-radius: 20px;
            padding: 2rem;
            margin: 0 auto 1.5rem;
            box-shadow: var(--shadow);
            display: flex;
            align-items: center;
            gap: 20px;
            width: 100%;
        }

        .neon-header h1 {
            color: var(--cyan);
            letter-spacing: 0.1em;
            margin: 0;
            font-weight: 800;
        }

        .header-badges {
            display: flex;
            gap: 10px;
            margin-top: 15px;
            flex-wrap: wrap;
        }

        .stButton {
            width: 100%;
        }

        .header-badge {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.08);
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.78rem;
            color: var(--text-dim);
            font-family: 'JetBrains Mono', monospace !important;
        }

        .premium-panel {
            background: linear-gradient(180deg, rgba(12, 22, 36, 0.95) 0%, rgba(9, 17, 29, 0.9) 100%);
            border: 1px solid rgba(31, 231, 255, 0.12);
            border-radius: 18px;
            padding: 1rem 1.15rem;
            box-shadow: 0 18px 54px rgba(0, 0, 0, 0.28);
            margin: 0 auto 1rem;
            width: 100%;
        }

        .premium-subtitle {
            color: var(--text-dim);
            font-size: 0.92rem;
            margin: 0.35rem 0 0;
        }

        .hero-card {
            border-radius: 18px;
            padding: 2.5rem;
            text-align: center;
            margin: 1.5rem 0;
            border: 1px solid transparent;
            box-shadow: var(--shadow);
        }

        .hero-card.normal {
            background: linear-gradient(180deg, rgba(0, 245, 160, 0.08) 0%, rgba(8, 24, 24, 0.92) 100%);
            border-color: rgba(0, 245, 160, 0.45);
        }

        .hero-card.tunnel {
            background: linear-gradient(180deg, rgba(255, 77, 109, 0.08) 0%, rgba(31, 13, 18, 0.94) 100%);
            border-color: rgba(255, 77, 109, 0.48);
        }

        .flow-container {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 10px;
            margin-top: 20px;
            flex-wrap: wrap;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.75rem;
        }

        .flow-chip {
            padding: 6px 12px;
            border-radius: 999px;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            color: var(--text-dim);
        }

        .info-card {
            background-color: var(--bg-card-soft);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 16px 42px rgba(0, 0, 0, 0.22);
        }

        .info-card h4 {
            color: var(--cyan);
            margin-top: 0;
        }

        .sidebar-item {
            background: rgba(255,255,255,0.03);
            border-radius: 12px;
            padding: 12px;
            margin-bottom: 10px;
            border: 1px solid rgba(255,255,255,0.05);
        }

        .stButton > button {
            background: linear-gradient(90deg, var(--blue), var(--cyan)) !important;
            color: #02070d !important;
            font-weight: 800 !important;
            border: none !important;
            border-radius: 12px !important;
            min-height: 3rem;
            box-shadow: 0 12px 28px rgba(40, 153, 255, 0.22);
        }

        .stDownloadButton > button {
            border-radius: 12px !important;
        }

        .stTextInput > div > div > input,
        .stTextArea textarea,
        input[type="text"],
        textarea {
            background-color: #f4f7fb !important;
            color: #0b1220 !important;
            -webkit-text-fill-color: #0b1220 !important;
            caret-color: #0b1220 !important;
            border-radius: 14px !important;
            border: 1px solid rgba(255,255,255,0.08) !important;
            font-weight: 500 !important;
        }

        .stTextInput > div > div > input::placeholder,
        .stTextArea textarea::placeholder,
        input[type="text"]::placeholder,
        textarea::placeholder {
            color: #6b7280 !important;
            -webkit-text-fill-color: #6b7280 !important;
            opacity: 1 !important;
        }

        .stFileUploader > div {
            background-color: #f4f7fb !important;
            color: #0b1220 !important;
            border-radius: 14px !important;
            border: 1px solid rgba(255,255,255,0.08) !important;
        }

        .stFileUploader label,
        .stFileUploader small,
        .stFileUploader div,
        .stFileUploader span,
        .stFileUploader button {
            color: #0b1220 !important;
            -webkit-text-fill-color: #0b1220 !important;
        }

        .stFileUploader [data-testid="stFileUploaderDropzoneInstructions"] span,
        .stFileUploader [data-testid="stFileUploaderDropzoneInstructions"] small,
        .stFileUploader [data-testid="stFileUploaderFileName"],
        .stFileUploader [data-testid="stFileUploaderDropzone"] small {
            color: #334155 !important;
            -webkit-text-fill-color: #334155 !important;
            opacity: 1 !important;
        }

        .module-switcher {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-top: 1rem;
        }

        .module-switcher button {
            width: 100%;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
        }

        @media (max-width: 960px) {
            .neon-header {
                padding: 1.5rem;
            }

            [data-testid="stSidebar"] {
                min-width: 280px !important;
            }
        }
        </style>
    """, unsafe_allow_html=True)


# --- DATA LOADING & CACHING ---
@st.cache_resource
def load_query_models():
    try:
        xgb = joblib.load("xgboost_dns_classifier.joblib")
        iso = joblib.load("isolation_forest_anomaly.joblib")
        with open("dns_model_metadata.json", "r") as f:
            meta = json.load(f)
        return xgb, iso, meta
    except Exception as e:
        return None, None, str(e)

@st.cache_resource
def load_behavior_models():
    try:
        xgb = joblib.load("behavioral_xgboost.joblib")
        iso = joblib.load("behavioral_isolation_forest.joblib")
        with open("behavior_model_metadata.json", "r") as f:
            meta = json.load(f)
        return xgb, iso, meta
    except Exception as e:
        return None, None, str(e)

@st.cache_resource
def get_shap_explainer(_model):
    if not SHAP_AVAILABLE or _model is None:
        return None
    try:
        return shap.TreeExplainer(_model)
    except Exception:
        return None

q_xgb, q_iso, q_meta = load_query_models()
b_xgb, b_iso, b_meta = load_behavior_models()
explainer = get_shap_explainer(q_xgb)

if "recent_scans" not in st.session_state:
    st.session_state.recent_scans = []
if "behavior_df" not in st.session_state:
    st.session_state.behavior_df = None
    st.session_state.behavior_source = None


# --- PREDICTION LOGIC ---
def predict_query(domain, xgb, iso, meta, add_to_recent=True):
    if not domain or xgb is None:
        return None
    feats = extract_features(domain)

    x_xgb = pd.DataFrame([feats])[meta["xgb_feature_cols"]]
    prob = xgb.predict_proba(x_xgb)[0][1]
    is_tunneling = prob >= meta["xgb_threshold"]

    x_iso = pd.DataFrame([feats])[meta["iso_feature_cols"]]
    iso_score = iso.decision_function(x_iso)[0]
    is_anomaly = iso_score < meta["iso_threshold"]

    shap_vals = explainer.shap_values(x_xgb)[0] if explainer else None

    result = {
        "domain": domain,
        "is_tunneling": is_tunneling,
        "prob": prob,
        "is_anomaly": is_anomaly,
        "iso_score": iso_score,
        "features": feats,
        "shap": shap_vals,
        "type": "Query"
    }

    if add_to_recent:
        st.session_state.recent_scans.insert(0, result)
        deduped = []
        seen = set()
        for item in st.session_state.recent_scans:
            if item["domain"] not in seen:
                deduped.append(item)
                seen.add(item["domain"])
        st.session_state.recent_scans = deduped[:4]

    return result

def predict_behavior_windows(df, xgb, iso, meta):
    if df.empty or xgb is None:
        return None

    try:
        X = df[meta["behavior_feature_cols"]].copy()
    except KeyError as e:
        st.error(f"Missing behavior features: {e}")
        return None

    xgb_probs = xgb.predict_proba(X)[:, 1]
    raw_iso = iso.decision_function(X)
    anomaly_scores = -raw_iso

    norm_iso = (anomaly_scores - meta["iso_min"]) / (meta["iso_max"] - meta["iso_min"])
    norm_iso = np.clip(norm_iso, 0, 1)

    hybrid_score = (meta["hybrid_xgb_weight"] * xgb_probs) + (meta["hybrid_iso_weight"] * norm_iso)
    labels = hybrid_score >= meta["behavior_hybrid_threshold"]

    results_df = df.copy()
    results_df["behavior_xgb_score"] = xgb_probs
    results_df["behavior_if_score"] = norm_iso
    results_df["hybrid_score"] = hybrid_score
    results_df["predicted_label"] = labels.astype(int)

    return results_df


# --- RENDERING HELPERS ---
def render_header():
    st.markdown("""
        <div class="neon-header">
            <div style="font-size: 3rem; filter: drop-shadow(0 0 12px rgba(31, 231, 255, 0.45)); flex-shrink: 0;">🛡️</div>
            <div style="width: 100%;">
                <h1>CYBERSHIELD</h1>
                <h3 style="margin: 6px 0 0; font-size: 1.2rem; color: white;">DNS Tunnel Detection Console</h3>
                <p style="margin:0; font-size: 0.95rem; color: var(--cyan); margin-top: 8px;">Query-level classification and behavioral DNS anomaly detection</p>
                <div class="header-badges">
                    <span class="header-badge">XGBoost Primary</span>
                    <span class="header-badge">Isolation Forest Anomaly</span>
                    <span class="header-badge">Behavioral Hybrid</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

def render_top_navigation(nav_options):
    current = st.session_state.get("top_nav", nav_options[0])
    st.markdown("<div class='premium-panel'><p class='premium-subtitle'>Choose a demo module</p></div>", unsafe_allow_html=True)
    cols = st.columns(len(nav_options), gap="medium")
    for index, option in enumerate(nav_options):
        button_type = "primary" if current == option else "secondary"
        if cols[index].button(option, key=f"nav_btn_{index}", use_container_width=True, type=button_type):
            st.session_state.top_nav = option
            current = option
    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    return current

def render_section_intro(title, subtitle):
    st.markdown(
        f"""
        <div class="premium-panel">
            <h3 style="color: var(--cyan); margin: 0;">{title}</h3>
            <p class="premium-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_sidebar(nav_options):
    return st.session_state.get("top_nav", nav_options[0])


# --- PAGES ---
def render_query_page():
    render_section_intro(
        "DOMAIN ANALYSIS",
        "Present single-query predictions with confidence, anomaly support, and feature attribution.",
    )
    if not q_xgb:
        st.error(f"Query models not loaded. Please check model files. Error: {q_meta}")
        return

    c1, c2 = st.columns([5, 1.2])
    with c1:
        query_input = st.text_input("DNS Query", placeholder="e.g. google.com", label_visibility="collapsed")
    with c2:
        btn = st.button("ANALYZE", use_container_width=True)

    st.caption("Examples: `google.com` · `api.cloudflare.com` · `dns-tunnel.example.com`")

    if btn and not query_input.strip():
        st.warning("Enter a domain before running analysis.")
        return

    if btn and query_input:
        with st.spinner("Analyzing query..."):
            res = predict_query(normalize_query(query_input), q_xgb, q_iso, q_meta)

        if not res:
            st.error("Unable to analyze the query.")
            return

        card_class = "tunnel" if res["is_tunneling"] else "normal"
        title = "DNS TUNNELING DETECTED" if res["is_tunneling"] else "DNS QUERY NORMAL"
        color = "var(--red)" if res["is_tunneling"] else "var(--green)"

        html_content = f"""
<div class="hero-card {card_class}">
    <h1 style="color: {color}; margin: 0; font-size: 2.5rem;">{title}</h1>
    <p style="font-size: 1.2rem; color: white;">{res['domain']}</p>
    <div style="display: flex; justify-content: center; gap: 40px; margin-top: 20px; flex-wrap: wrap;">
        <div>
            <p style="color: var(--text-dim); margin:0; font-size: 0.8rem;">XGBoost Probability</p>
            <h2 style="margin:0;">{res['prob']:.2%}</h2>
        </div>
        <div>
            <p style="color: var(--text-dim); margin:0; font-size: 0.8rem;">IF Anomaly Score</p>
            <h2 style="margin:0;">{res['iso_score']:.4f}</h2>
        </div>
    </div>
    <p style="margin-top: 25px; color: var(--text-dim); font-size: 0.9rem;">
        Final label is produced by XGBoost. Isolation Forest provides supporting anomaly evidence.
    </p>
    <div class="flow-container">
        <div class="flow-chip">Input</div> <span style="color:var(--text-dim)">→</span>
        <div class="flow-chip" style="border-color: var(--cyan); color: var(--cyan);">XGBoost</div> <span style="color:var(--text-dim)">→</span>
        <div class="flow-chip">IF Anomaly Score</div> <span style="color:var(--text-dim)">→</span>
        <div class="flow-chip" style="border-color: {color}; color: {color}; font-weight: bold;">Final Result</div>
    </div>
</div>
"""
        st.markdown(html_content, unsafe_allow_html=True)

        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("<h4 style='color: var(--cyan);'>Feature Values</h4>", unsafe_allow_html=True)
            df_f = pd.DataFrame(list(res["features"].items()), columns=["Feature", "Value"]).head(15)
            st.dataframe(df_f, use_container_width=True, hide_index=True)

        with sc2:
            st.markdown("<h4 style='color: var(--cyan);'>SHAP Explanation (XGBoost)</h4>", unsafe_allow_html=True)
            if res["shap"] is not None:
                df_s = pd.DataFrame({"Feature": q_meta["xgb_feature_cols"], "Impact": res["shap"]}).sort_values(by="Impact", key=abs).tail(10)
                fig = px.bar(
                    df_s,
                    x="Impact",
                    y="Feature",
                    orientation='h',
                    template="plotly_dark",
                    color="Impact",
                    color_continuous_scale=[[0, "#1fe7ff"], [0.5, "#4a8cff"], [1, "#ff4d6d"]],
                )
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(l=0, r=0, t=0, b=0),
                    height=350,
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("SHAP unavailable. Showing XGBoost feature importance.")
                df_imp = pd.DataFrame({"Feature": q_meta["xgb_feature_cols"], "Imp": q_xgb.feature_importances_}).sort_values(by="Imp").tail(10)
                st.bar_chart(df_imp.set_index("Feature"))

def render_batch_page():
    render_section_intro(
        "BATCH QUERY DEMO",
        "Run multiple domains at once for a clean classroom demonstration and export-ready results.",
    )
    if not q_xgb:
        st.error("Query models missing.")
        return

    left, right = st.columns([1.1, 1])
    with left:
        uploaded = st.file_uploader("Upload demo_queries.csv", type=["csv"])
    with right:
        text_in = st.text_area("Or paste queries (one per line)", height=158)

    demo_queries = []
    if os.path.exists("demo_queries.csv"):
        if st.button("Load Demo Query File"):
            try:
                demo_queries = pd.read_csv("demo_queries.csv").iloc[:, 0].dropna().astype(str).tolist()
                st.session_state.batch_queries = "\n".join(demo_queries)
                st.success("Loaded demo_queries.csv")
                text_in = st.session_state.batch_queries
            except Exception as e:
                st.error(f"Error loading demo queries: {e}")

    if "batch_queries" in st.session_state and not text_in:
        text_in = st.session_state.batch_queries

    if st.button("Analyze Batch", type="primary"):
        queries = []
        if uploaded:
            try:
                queries = pd.read_csv(uploaded).iloc[:, 0].dropna().astype(str).tolist()
            except Exception:
                st.error("Error reading CSV.")
        elif text_in:
            queries = [normalize_query(q.strip()) for q in text_in.split("\n") if q.strip()]
        elif demo_queries:
            queries = [normalize_query(q) for q in demo_queries]

        if not queries:
            st.warning("Upload a CSV, paste queries, or load the demo file first.")
            return

        results = []
        bar = st.progress(0)
        for i, q in enumerate(queries):
            r = predict_query(q, q_xgb, q_iso, q_meta, add_to_recent=False)
            if r:
                results.append({
                    "Query": q,
                    "Final Label": "Tunneling" if r["is_tunneling"] else "Normal",
                    "XGB Score": round(r["prob"], 4),
                    "IF Anomaly Score": round(r["iso_score"], 4),
                    "Anomaly Status": "Anomalous" if r["is_anomaly"] else "Normal-like"
                })
            bar.progress((i + 1) / len(queries))

        if not results:
            st.error("No valid batch predictions were produced.")
            return

        df_res = pd.DataFrame(results)
        st.dataframe(df_res, use_container_width=True, hide_index=True)
        st.download_button("Download CSV", df_res.to_csv(index=False), "batch_results.csv", "text/csv")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Queries", len(results))
        c2.metric("Normal", len(df_res[df_res["Final Label"] == "Normal"]))
        c3.metric("Tunneling", len(df_res[df_res["Final Label"] == "Tunneling"]))
        c4.metric("Anomalous", len(df_res[df_res["Anomaly Status"] == "Anomalous"]))

def render_behavior_page():
    render_section_intro(
        "BEHAVIORAL ANALYSIS",
        "Analyze 100-event DNS windows for behavioral anomalies and hybrid tunneling detection.",
    )
    st.info("Each row represents a 100-event DNS behavior window extracted from PCAP traffic.")

    if not b_xgb:
        st.error(f"Behavioral models not loaded. Missing behavioral files. Error: {b_meta}")
        return

    uploaded = st.file_uploader("Upload demo_behavior_windows.csv", type=["csv"])

    if uploaded is not None:
        try:
            st.session_state.behavior_df = pd.read_csv(uploaded)
            st.session_state.behavior_source = uploaded.name
        except Exception as e:
            st.error(f"Error reading uploaded CSV: {e}")
            st.session_state.behavior_df = None
            st.session_state.behavior_source = None

    col1, col2 = st.columns([1.1, 4])
    with col1:
        if os.path.exists("demo_behavior_windows.csv") and st.button("Load Demo File"):
            try:
                st.session_state.behavior_df = pd.read_csv("demo_behavior_windows.csv")
                st.session_state.behavior_source = "demo_behavior_windows.csv"
                st.success("Demo file loaded!")
            except Exception as e:
                st.error(f"Error loading demo file: {e}")

    df = st.session_state.behavior_df
    if df is not None:
        st.markdown(f"**Loaded Source:** `{st.session_state.behavior_source}` ({len(df)} windows)")
        try:
            if st.button("Run Behavioral Hybrid", type="primary"):
                with st.spinner("Processing behavior windows..."):
                    res_df = predict_behavior_windows(df, b_xgb, b_iso, b_meta)

                if res_df is None:
                    st.error("Behavioral analysis could not be completed.")
                    return

                tunnels = res_df["predicted_label"].sum()
                normals = len(res_df) - tunnels

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Windows", len(res_df))
                c2.metric("Normal Windows", normals)
                c3.metric("Tunneling Windows", tunnels)

                if "label" in res_df.columns:
                    acc = (res_df["predicted_label"] == res_df["label"]).mean()
                    st.success(f"**Accuracy on Labelled Data:** {acc:.2%}")

                display_cols = ["behavior_xgb_score", "behavior_if_score", "hybrid_score", "predicted_label"]
                if "group" in res_df.columns:
                    display_cols.insert(0, "group")
                if "label" in res_df.columns:
                    display_cols.insert(1, "label")

                st.markdown("<h4 style='color: var(--cyan);'>Window Results</h4>", unsafe_allow_html=True)
                st.dataframe(res_df[display_cols].round(4), use_container_width=True, hide_index=True)
                st.download_button("Download CSV", res_df.to_csv(index=False), "behavioral_results.csv", "text/csv")

                if "group" in res_df.columns and "label" in res_df.columns:
                    st.markdown("<h4 style='color: var(--cyan);'>Group-wise Performance</h4>", unsafe_allow_html=True)
                    res_df["Correct"] = res_df["predicted_label"] == res_df["label"]
                    group_perf = res_df.groupby("group").agg(
                        Total=("group", "count"),
                        Accuracy=("Correct", "mean")
                    ).reset_index()
                    group_perf["Accuracy"] = group_perf["Accuracy"].apply(lambda x: f"{x:.2%}")
                    st.dataframe(group_perf, use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(f"Error processing CSV: {e}")

def render_model_info_page():
    render_section_intro(
        "MODEL ARCHITECTURE",
        "Summarize the model stack, feature families, and required demo assets for presentation.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="info-card">
            <h4>Dataset Origin</h4>
            <p style='color: var(--text-dim)'>GGY DNS-Tunnel-Datasets</p>
            <hr style="border-color: rgba(255,255,255,0.1);">
            <h4>Feature Groups</h4>
            <ul style='color: var(--text-dim); font-size: 0.9rem;'>
                <li>Lexical</li>
                <li>Statistical</li>
                <li>Structural</li>
                <li>Encoding-based</li>
                <li>Behavioral (Windowed)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h4>Query-Level Model</h4>
            <p style='color: var(--text-dim); font-size: 0.9rem;'>
            <b>XGBoost:</b> Final query prediction.<br>
            <b>IsolationForest:</b> Anomaly explanation.<br>
            <i>Limitation:</i> Analyzes individual domains without contextual memory.
            </p>
            <hr style="border-color: rgba(255,255,255,0.1);">
            <h4>Behavioral Model</h4>
            <p style='color: var(--text-dim); font-size: 0.9rem;'>
            <b>XGBoost + IsolationForest Hybrid</b><br>
            <b>Window size:</b> 100 DNS events.<br>
            <i>Requirement:</i> Needs PCAP/log-derived behavior windows.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        <div class="info-card">
            <h4>Required Files</h4>
            <div style="display: flex; gap: 40px; flex-wrap: wrap; color: var(--text-dim); font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;">
                <div>
                    <b style="color: white; font-family: 'Inter', sans-serif;">Query Mode</b><br>
                    xgboost_dns_classifier.joblib<br>
                    isolation_forest_anomaly.joblib<br>
                    dns_model_metadata.json<br>
                    demo_queries.csv
                </div>
                <div>
                    <b style="color: white; font-family: 'Inter', sans-serif;">Behavior Mode</b><br>
                    behavioral_xgboost.joblib<br>
                    behavioral_isolation_forest.joblib<br>
                    behavior_model_metadata.json<br>
                    demo_behavior_windows.csv
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)


# --- MAIN APP EXECUTION ---
apply_neon_theme()
nav_options = ["Query Analysis", "Behavioral Analysis", "Batch Demo", "Model Info"]
render_sidebar(nav_options)
page = render_top_navigation(nav_options)
render_header()

if page == "Query Analysis":
    render_query_page()
elif page == "Batch Demo":
    render_batch_page()
elif page == "Behavioral Analysis":
    render_behavior_page()
elif page == "Model Info":
    render_model_info_page()
