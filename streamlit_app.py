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
    initial_sidebar_state="expanded"
)

# --- CSS STYLING ---
def apply_neon_theme():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=JetBrains+Mono:wght@400;700&display=swap');

        :root {
            --bg-main: #050914;
            --bg-sidebar: #050b16;
            --bg-card: #0b1726;
            --cyan: #00e5ff;
            --blue: #3b82f6;
            --green: #00f5a0;
            --red: #ff2d55;
            --amber: #f59e0b;
            --text-main: #ffffff;
            --text-dim: #94a3b8;
        }

        .stApp {
            background-color: var(--bg-main);
            color: var(--text-main);
        }
        
        [data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid rgba(0, 229, 255, 0.15);
        }

        h1, h2, h3, p, button, label, input {
            font-family: 'Inter', sans-serif !important;
        }
        .mono {
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Header Card */
        .neon-header {
            background-color: var(--bg-card);
            border: 1px solid rgba(0, 229, 255, 0.2);
            border-radius: 12px;
            padding: 2rem;
            margin-bottom: 2rem;
            box-shadow: 0 0 20px rgba(0, 229, 255, 0.05);
            display: flex;
            align-items: center;
            gap: 20px;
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
        }
        .header-badge {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.75rem;
            color: var(--text-dim);
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Result Hero Card */
        .hero-card {
            border-radius: 12px;
            padding: 2.5rem;
            text-align: center;
            margin: 1.5rem 0;
            border: 1px solid transparent;
        }
        .hero-card.normal {
            background: rgba(0, 245, 160, 0.05);
            border-color: var(--green);
            box-shadow: 0 0 30px rgba(0, 245, 160, 0.15);
        }
        .hero-card.tunnel {
            background: rgba(255, 45, 85, 0.05);
            border-color: var(--red);
            box-shadow: 0 0 30px rgba(255, 45, 85, 0.15);
        }
        
        .flow-container {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 10px;
            margin-top: 20px;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.75rem;
        }
        .flow-chip {
            padding: 4px 12px;
            border-radius: 4px;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            color: var(--text-dim);
        }

        /* Model Info Cards */
        .info-card {
            background-color: var(--bg-card);
            border: 1px solid rgba(0, 229, 255, 0.15);
            border-radius: 8px;
            padding: 1.5rem;
            margin-bottom: 1rem;
        }
        
        .info-card h4 {
            color: var(--cyan);
            margin-top: 0;
        }

        /* Buttons & Inputs */
        .stButton > button {
            background: linear-gradient(90deg, var(--blue), var(--cyan)) !important;
            color: #000 !important;
            font-weight: 800 !important;
            border: none !important;
            border-radius: 6px !important;
        }
        .stTextInput > div > div > input {
            background-color: rgba(255,255,255,0.05) !important;
            color: white !important;
        }
        
        /* Sidebar items */
        .sidebar-item {
            background: rgba(255,255,255,0.03);
            border-radius: 6px;
            padding: 10px;
            margin-bottom: 10px;
            border: 1px solid rgba(255,255,255,0.05);
        }

        [data-testid="stDataFrame"] { border: 1px solid rgba(0, 229, 255, 0.15); border-radius: 8px; }
        header { visibility: hidden; }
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
    if not SHAP_AVAILABLE or _model is None: return None
    try:
        return shap.TreeExplainer(_model)
    except:
        return None

q_xgb, q_iso, q_meta = load_query_models()
b_xgb, b_iso, b_meta = load_behavior_models()
explainer = get_shap_explainer(q_xgb)

if "recent_scans" not in st.session_state:
    st.session_state.recent_scans = []


# --- PREDICTION LOGIC ---
def predict_query(domain, xgb, iso, meta):
    if not domain or xgb is None: return None
    feats = extract_features(domain)
    
    # XGBoost Phase (Primary)
    x_xgb = pd.DataFrame([feats])[meta["xgb_feature_cols"]]
    prob = xgb.predict_proba(x_xgb)[0][1]
    is_tunneling = prob >= meta["xgb_threshold"]
    
    # IsoForest Phase (Explanation)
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
    
    # Update state
    st.session_state.recent_scans.insert(0, result)
    st.session_state.recent_scans = st.session_state.recent_scans[:4]
    
    return result

def predict_behavior_windows(df, xgb, iso, meta):
    if df.empty or xgb is None: return None
    
    try:
        X = df[meta["behavior_feature_cols"]].copy()
    except KeyError as e:
        st.error(f"Missing behavior features: {e}")
        return None
        
    # Behavioral XGBoost Probability
    xgb_probs = xgb.predict_proba(X)[:, 1]
    
    # Behavioral IsoForest Score (negative decision function as per requirement)
    raw_iso = iso.decision_function(X)
    anomaly_scores = -raw_iso
    
    # Min-max scale and clip
    norm_iso = (anomaly_scores - meta["iso_min"]) / (meta["iso_max"] - meta["iso_min"])
    norm_iso = np.clip(norm_iso, 0, 1)
    
    # Hybrid Score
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
            <div style="font-size: 3rem; filter: drop-shadow(0 0 10px var(--cyan));">🛡️</div>
            <div>
                <h1>CYBERSHIELD</h1>
                <p style="margin:0; font-size: 1.1rem; color: white;">DNS Tunnel Detection Console</p>
                <p style="margin:0; font-size: 0.8rem; color: var(--cyan); margin-top: 5px;">Query-level classification and behavioral DNS anomaly detection</p>
                <div class="header-badges">
                    <span class="header-badge">XGBoost Primary</span>
                    <span class="header-badge">Isolation Forest Anomaly</span>
                    <span class="header-badge">Behavioral Hybrid</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

def render_sidebar(nav_options):
    with st.sidebar:
        st.markdown("<h2 style='color: var(--cyan); letter-spacing: 0.1em;'>🛡️ CYBERSHIELD</h2>", unsafe_allow_html=True)
        st.divider()
        page = st.radio("Navigation", nav_options)
        
        st.markdown("<p style='font-size: 0.75rem; color: var(--text-dim); margin-top: 20px;'>MODEL OVERVIEW</p>", unsafe_allow_html=True)
        st.markdown("""
            <div class="sidebar-item">
                <p style='margin:0; font-size: 0.8rem; color: var(--cyan);'><b>Query Model</b></p>
                <p style='margin:0; font-size: 0.7rem; color: var(--text-dim);'>XGBoost + IF explanation</p>
            </div>
            <div class="sidebar-item">
                <p style='margin:0; font-size: 0.8rem; color: var(--cyan);'><b>Behavioral Model</b></p>
                <p style='margin:0; font-size: 0.7rem; color: var(--text-dim);'>XGBoost + IF hybrid</p>
            </div>
            <div class="sidebar-item">
                <p style='margin:0; font-size: 0.8rem; color: var(--cyan);'><b>Dataset</b></p>
                <p style='margin:0; font-size: 0.7rem; color: var(--text-dim);'>GGY DNS-Tunnel-Datasets</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<p style='font-size: 0.75rem; color: var(--text-dim); margin-top: 20px;'>RECENT SCANS</p>", unsafe_allow_html=True)
        for s in st.session_state.recent_scans:
            color = "var(--red)" if s["is_tunneling"] else "var(--green)"
            st.markdown(f"""
                <div class="sidebar-item" style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 0.7rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 140px;">{s['domain']}</span>
                    <span style="width: 8px; height: 8px; border-radius: 50%; background-color: {color}; box-shadow: 0 0 5px {color};"></span>
                </div>
            """, unsafe_allow_html=True)
            
    return page


# --- PAGES ---
def render_query_page():
    st.markdown("<h3 style='color: var(--cyan);'>DOMAIN ANALYSIS</h3>", unsafe_allow_html=True)
    if not q_xgb:
        st.error(f"Query models not loaded. Please check model files. Error: {q_meta}")
        return

    c1, c2 = st.columns([4, 1])
    with c1:
        query_input = st.text_input("DNS Query", placeholder="e.g. google.com", label_visibility="collapsed")
    with c2:
        btn = st.button("ANALYZE", use_container_width=True)
    
    st.write("Examples: `google.com`, `api.cloudflare.com`, `dns-tunnel.example.com`")
    
    if btn and query_input:
        with st.spinner("Analyzing..."):
            res = predict_query(query_input, q_xgb, q_iso, q_meta)
            
            card_class = "tunnel" if res["is_tunneling"] else "normal"
            title = "DNS TUNNELING DETECTED" if res["is_tunneling"] else "DNS QUERY NORMAL"
            color = "var(--red)" if res["is_tunneling"] else "var(--green)"
            
            html_content = f"""
<div class="hero-card {card_class}">
    <h1 style="color: {color}; margin: 0; font-size: 2.5rem;">{title}</h1>
    <p style="font-size: 1.2rem; color: white;">{res['domain']}</p>
    <div style="display: flex; justify-content: center; gap: 40px; margin-top: 20px;">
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
            
            st.markdown("---")
            
            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown("<h4 style='color: var(--cyan);'>Feature Values</h4>", unsafe_allow_html=True)
                df_f = pd.DataFrame(list(res["features"].items()), columns=["Feature", "Value"]).head(15)
                st.dataframe(df_f, use_container_width=True, hide_index=True)
                
            with sc2:
                st.markdown("<h4 style='color: var(--cyan);'>SHAP Explanation (XGBoost)</h4>", unsafe_allow_html=True)
                if res["shap"] is not None:
                    df_s = pd.DataFrame({"Feature": q_meta["xgb_feature_cols"], "Impact": res["shap"]}).sort_values(by="Impact", key=abs).tail(10)
                    fig = px.bar(df_s, x="Impact", y="Feature", orientation='h', template="plotly_dark", color="Impact", color_continuous_scale=[[0, "#00e5ff"], [0.5, "#3b82f6"], [1, "#ff2d55"]])
                    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0,r=0,t=0,b=0), height=350, coloraxis_showscale=False)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("SHAP unavailable. Showing XGBoost feature importance.")
                    df_imp = pd.DataFrame({"Feature": q_meta["xgb_feature_cols"], "Imp": q_xgb.feature_importances_}).sort_values(by="Imp").tail(10)
                    st.bar_chart(df_imp.set_index("Feature"))

def render_batch_page():
    st.markdown("<h3 style='color: var(--cyan);'>BATCH QUERY DEMO</h3>", unsafe_allow_html=True)
    if not q_xgb:
        st.error("Query models missing.")
        return
        
    uploaded = st.file_uploader("Upload demo_queries.csv", type=["csv"])
    text_in = st.text_area("Or paste queries (one per line)", height=150)
    
    if st.button("Analyze Batch", type="primary"):
        queries = []
        if uploaded:
            try:
                queries = pd.read_csv(uploaded).iloc[:, 0].tolist()
            except Exception as e:
                st.error("Error reading CSV.")
        elif text_in:
            queries = [q.strip() for q in text_in.split("\n") if q.strip()]
            
        if queries:
            results = []
            bar = st.progress(0)
            for i, q in enumerate(queries):
                r = predict_query(q, q_xgb, q_iso, q_meta)
                if r:
                    results.append({
                        "Query": q,
                        "Final Label": "Tunneling" if r["is_tunneling"] else "Normal",
                        "XGB Score": round(r["prob"], 4),
                        "IF Anomaly Score": round(r["iso_score"], 4),
                        "Anomaly Status": "Anomalous" if r["is_anomaly"] else "Normal-like"
                    })
                bar.progress((i + 1) / len(queries))
                
            df_res = pd.DataFrame(results)
            st.dataframe(df_res, use_container_width=True, hide_index=True)
            st.download_button("Download CSV", df_res.to_csv(index=False), "batch_results.csv", "text/csv")
            
            st.markdown("---")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Queries", len(results))
            c2.metric("Normal", len(df_res[df_res["Final Label"] == "Normal"]))
            c3.metric("Tunneling", len(df_res[df_res["Final Label"] == "Tunneling"]))
            c4.metric("Anomalous", len(df_res[df_res["Anomaly Status"] == "Anomalous"]))

def render_behavior_page():
    st.markdown("<h3 style='color: var(--cyan);'>BEHAVIORAL ANALYSIS</h3>", unsafe_allow_html=True)
    st.info("Each row represents a 100-event DNS behavior window extracted from PCAP traffic.")
    
    if not b_xgb:
        st.error(f"Behavioral models not loaded. Missing behavioral files. Error: {b_meta}")
        return
        
    uploaded = st.file_uploader("Upload demo_behavior_windows.csv", type=["csv"])
    
    col1, col2 = st.columns([1, 4])
    load_demo = False
    with col1:
        if os.path.exists("demo_behavior_windows.csv"):
            load_demo = st.button("Load Demo File")
            
    if uploaded or load_demo:
        try:
            if load_demo:
                df = pd.read_csv("demo_behavior_windows.csv")
            else:
                df = pd.read_csv(uploaded)
                
            if st.button("Run Behavioral Hybrid", type="primary"):
                with st.spinner("Processing behavior windows..."):
                    res_df = predict_behavior_windows(df, b_xgb, b_iso, b_meta)
                    
                    if res_df is not None:
                        tunnels = res_df["predicted_label"].sum()
                        normals = len(res_df) - tunnels
                        
                        st.markdown("---")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Total Windows", len(res_df))
                        c2.metric("Normal Windows", normals)
                        c3.metric("Tunneling Windows", tunnels)
                        
                        if "label" in res_df.columns:
                            acc = (res_df["predicted_label"] == res_df["label"]).mean()
                            st.success(f"**Accuracy on Labelled Data:** {acc:.2%}")
                        
                        display_cols = ["behavior_xgb_score", "behavior_if_score", "hybrid_score", "predicted_label"]
                        if "group" in res_df.columns: display_cols.insert(0, "group")
                        if "label" in res_df.columns: display_cols.insert(1, "label")
                        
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
    st.markdown("<h3 style='color: var(--cyan);'>MODEL ARCHITECTURE</h3>", unsafe_allow_html=True)
    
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
            <div style="display: flex; gap: 40px; color: var(--text-dim); font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;">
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
page = render_sidebar(["Query Analysis", "Behavioral Analysis", "Batch Demo", "Model Info"])
render_header()

if page == "Query Analysis":
    render_query_page()
elif page == "Batch Demo":
    render_batch_page()
elif page == "Behavioral Analysis":
    render_behavior_page()
elif page == "Model Info":
    render_model_info_page()

