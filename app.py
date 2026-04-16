"""
app.py  –  Streamlit Frontend Dashboard
Privacy-Preserving Sleep Health Risk Analysis using Federated Learning
"""

import json
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# torch is imported lazily (only when prediction is needed)
# to avoid DLL conflicts on systems with multiple Python installs
def _load_torch():
    try:
        import torch
        return torch
    except OSError:
        return None

# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FL Sleep Health Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── glassmorphism dark theme CSS ───────────────────────────────────────────────
st.markdown("""
<style>
/* ── base ── */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
    background: #0a0e1a !important;
    color: #e2e8f0 !important;
}
.stApp { background: linear-gradient(135deg,#0a0e1a 0%,#0d1b2a 50%,#0a0e1a 100%) !important; }

/* ── glass card ── */
.glass-card {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.glass-card:hover { transform: translateY(-2px); box-shadow: 0 12px 40px rgba(0,0,0,0.5); }

/* ── metric card ── */
.metric-card {
    background: linear-gradient(135deg,rgba(99,102,241,0.15),rgba(139,92,246,0.1));
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-value { font-size: 2rem; font-weight: 700; color: #818cf8; }
.metric-label { font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }

/* ── section header ── */
.section-header {
    font-size: 1.3rem; font-weight: 600;
    background: linear-gradient(90deg,#818cf8,#c084fc);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.8rem;
}

/* ── badge ── */
.badge {
    display: inline-block; padding: 0.2rem 0.7rem;
    border-radius: 999px; font-size: 0.75rem; font-weight: 600;
}
.badge-green  { background:rgba(34,197,94,0.2);  color:#4ade80; border:1px solid rgba(34,197,94,0.3); }
.badge-yellow { background:rgba(234,179,8,0.2);  color:#facc15; border:1px solid rgba(234,179,8,0.3); }
.badge-red    { background:rgba(239,68,68,0.2);  color:#f87171; border:1px solid rgba(239,68,68,0.3); }
.badge-blue   { background:rgba(59,130,246,0.2); color:#60a5fa; border:1px solid rgba(59,130,246,0.3); }

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(10,14,26,0.95) !important;
    border-right: 1px solid rgba(255,255,255,0.08) !important;
}

/* ── buttons ── */
.stButton > button {
    background: linear-gradient(135deg,#6366f1,#8b5cf6) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 20px rgba(99,102,241,0.4) !important; }

/* ── inputs ── */
.stSlider > div > div > div { background: #6366f1 !important; }
.stNumberInput input, .stSelectbox select {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #e2e8f0 !important; border-radius: 8px !important;
}

/* ── progress bar ── */
.stProgress > div > div > div { background: linear-gradient(90deg,#6366f1,#c084fc) !important; }

/* ── log box ── */
.log-box {
    background: rgba(0,0,0,0.4); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px; padding: 1rem; font-family: monospace;
    font-size: 0.78rem; color: #a5f3fc; max-height: 280px; overflow-y: auto;
    white-space: pre-wrap;
}

/* ── insight box ── */
.insight-box {
    background: linear-gradient(135deg,rgba(16,185,129,0.1),rgba(5,150,105,0.05));
    border-left: 3px solid #10b981; border-radius: 8px;
    padding: 0.8rem 1rem; margin: 0.4rem 0; font-size: 0.9rem;
}

/* ── title ── */
.hero-title {
    font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(90deg,#818cf8,#c084fc,#f472b6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    line-height: 1.2;
}
.hero-sub { color: #64748b; font-size: 1rem; margin-top: 0.3rem; }
</style>
""", unsafe_allow_html=True)


# ── helpers ────────────────────────────────────────────────────────────────────

RESULTS_DIR = "results"
DATA_DIR = "data"

def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

def load_round_log():
    return load_json(os.path.join(RESULTS_DIR, "federated_rounds.json")) or []

def load_centralized():
    return load_json(os.path.join(RESULTS_DIR, "centralized_results.json"))

def load_federated():
    return load_json(os.path.join(RESULTS_DIR, "federated_results.json"))

def data_ready():
    return os.path.exists(os.path.join(DATA_DIR, "client_1_data.csv"))

def model_ready(name="centralized"):
    return os.path.exists(os.path.join(RESULTS_DIR, f"{name}_model.pt"))

# ── plotly theme helper ────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e2e8f0", family="Inter"),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
)

# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">⚙️ Configuration</div>', unsafe_allow_html=True)

    num_clients = st.slider("Number of FL Clients", 2, 5, 3)
    num_rounds  = st.slider("Training Rounds", 3, 10, 5)
    server_port = st.number_input("Server Port", value=8080, step=1)

    st.markdown("---")
    st.markdown('<div class="section-header">🚀 Actions</div>', unsafe_allow_html=True)

    if st.button("⚡ Run Preprocessing"):
        with st.spinner("Preprocessing dataset …"):
            result = subprocess.run(
                [sys.executable, "preprocessing.py"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                st.success("Preprocessing complete!")
                st.code(result.stdout[-800:] if len(result.stdout) > 800 else result.stdout)
            else:
                st.error("Preprocessing failed")
                st.code(result.stderr[-600:])

    if st.button("🧠 Train Centralized Model"):
        with st.spinner("Training centralized baseline …"):
            result = subprocess.run(
                [sys.executable, "centralized.py"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                st.success("Centralized training done!")
            else:
                st.error("Training failed")
                st.code(result.stderr[-600:])

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem;color:#475569;'>
    <b>FL Execution</b><br>
    Open 4 terminals:<br>
    <code>python server.py</code><br>
    <code>python client.py --client_id 1</code><br>
    <code>python client.py --client_id 2</code><br>
    <code>python client.py --client_id 3</code>
    </div>
    """, unsafe_allow_html=True)

# ── hero header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="glass-card">
  <div class="hero-title">🧠 Privacy-Preserving Sleep Health Risk Analysis</div>
  <div class="hero-sub">Federated Learning · Differential Privacy · Real-time Dashboard</div>
</div>
""", unsafe_allow_html=True)

# ── tabs ───────────────────────────────────────────────────────────────────────
tab_overview, tab_fl, tab_analysis, tab_predict, tab_explain = st.tabs([
    "📊 Overview", "🔗 Federated Training", "📈 Data Analysis", "🔮 Predict", "📚 Explainer"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab_overview:
    c_res = load_centralized()
    f_res = load_federated()

    # ── status cards ──────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        status = "✅ Ready" if data_ready() else "⚠️ Not generated"
        badge = "badge-green" if data_ready() else "badge-yellow"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value">📁</div>
          <div class="metric-label">Data Partitions</div>
          <span class="badge {badge}">{status}</span>
        </div>""", unsafe_allow_html=True)
    with col2:
        ready = bool(c_res)
        badge = "badge-green" if ready else "badge-yellow"
        acc = f"{c_res.get('sleep_quality_metrics',{}).get('accuracy',0)*100:.1f}%" if ready else "—"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value">{acc}</div>
          <div class="metric-label">Centralized Accuracy</div>
          <span class="badge {badge}">{'Trained' if ready else 'Not trained'}</span>
        </div>""", unsafe_allow_html=True)
    with col3:
        rounds_done = len(load_round_log())
        badge = "badge-green" if rounds_done > 0 else "badge-yellow"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value">{rounds_done}</div>
          <div class="metric-label">FL Rounds Done</div>
          <span class="badge {badge}">{'Active' if rounds_done > 0 else 'Idle'}</span>
        </div>""", unsafe_allow_html=True)
    with col4:
        f_acc = f_res.get("final_quality_acc", 0) * 100 if f_res else 0
        badge = "badge-green" if f_acc > 0 else "badge-yellow"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value">{f_acc:.1f}%</div>
          <div class="metric-label">Federated Accuracy</div>
          <span class="badge {badge}">{'Done' if f_acc > 0 else 'Pending'}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── comparison chart ──────────────────────────────────────────────────────
    if c_res and f_res:
        st.markdown('<div class="section-header">📊 Centralized vs Federated Comparison</div>',
                    unsafe_allow_html=True)

        metrics_labels = ["Accuracy", "Precision", "Recall", "F1"]

        # centralized – all 4 metrics available
        c_vals = [c_res["sleep_quality_metrics"].get(k.lower(), 0) for k in metrics_labels]

        # federated – read from saved JSON (avoids torch DLL issues in Streamlit)
        f_vals = [0.0, 0.0, 0.0, 0.0]
        if "sleep_quality_metrics" in f_res:
            fq = f_res["sleep_quality_metrics"]
            f_vals = [
                fq.get("accuracy", 0),
                fq.get("precision", 0),
                fq.get("recall", 0),
                fq.get("f1", 0),
            ]
        else:
            last_acc = f_res.get("final_quality_acc", 0)
            f_vals = [last_acc, 0, 0, 0]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="Centralized", x=metrics_labels, y=c_vals,
            marker_color="#6366f1", opacity=0.85,
            text=[f"{v*100:.1f}%" for v in c_vals],
            textposition="outside",
        ))
        fig.add_trace(go.Bar(
            name="Federated", x=metrics_labels, y=f_vals,
            marker_color="#c084fc", opacity=0.85,
            text=[f"{v*100:.1f}%" for v in f_vals],
            textposition="outside",
        ))
        fig.update_layout(
            barmode="group",
            title="Sleep Quality – Centralized vs Federated (All Metrics)",
            **PLOT_LAYOUT,
        )
        fig.update_yaxes(range=[0, 1.15], tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

    elif not c_res:
        st.info("Run preprocessing and train the centralized model to see comparison charts.")

    # ── confusion matrix ──────────────────────────────────────────────────────
    if c_res and "confusion_matrix_quality" in c_res:
        st.markdown('<div class="section-header">🔢 Confusion Matrix – Sleep Quality</div>',
                    unsafe_allow_html=True)
        cm = np.array(c_res["confusion_matrix_quality"])
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale="Purples",
            labels=dict(x="Predicted", y="Actual"),
            x=["Poor Sleep", "Good Sleep"], y=["Poor Sleep", "Good Sleep"],
        )
        fig_cm.update_layout(title="Confusion Matrix (Centralized)", **PLOT_LAYOUT)
        st.plotly_chart(fig_cm, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – FEDERATED TRAINING
# ══════════════════════════════════════════════════════════════════════════════
with tab_fl:
    st.markdown('<div class="section-header">🔗 Federated Learning Monitor</div>',
                unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.markdown("""
        <div class="glass-card">
        <b>How to start FL training:</b><br><br>
        <code>1. python server.py --rounds 5 --num_clients 3</code><br><br>
        <code>2. python client.py --client_id 1</code><br>
        <code>3. python client.py --client_id 2</code><br>
        <code>4. python client.py --client_id 3</code><br><br>
        Then click <b>Refresh</b> to see live updates.
        </div>
        """, unsafe_allow_html=True)

        if st.button("🔄 Refresh Training Logs"):
            st.rerun()

        auto_refresh = st.checkbox("Auto-refresh every 5s", value=False)
        if auto_refresh:
            time.sleep(5)
            st.rerun()

    with col_b:
        round_log = load_round_log()
        if round_log:
            total_rounds = num_rounds
            done = len(round_log)
            progress = done / total_rounds
            st.markdown(f"**Round {done} / {total_rounds}**")
            st.progress(min(progress, 1.0))

            # animated accuracy chart
            rounds_x = [r["round"] for r in round_log]
            q_accs   = [r["avg_quality_acc"] for r in round_log]
            i_accs   = [r["avg_insomnia_acc"] for r in round_log]
            losses   = [r["avg_loss"] for r in round_log]

            fig_fl = make_subplots(rows=1, cols=2,
                                   subplot_titles=["Accuracy per Round", "Loss per Round"])
            fig_fl.add_trace(go.Scatter(x=rounds_x, y=q_accs, mode="lines+markers",
                                        name="Quality Acc", line=dict(color="#818cf8", width=2),
                                        marker=dict(size=8)), row=1, col=1)
            fig_fl.add_trace(go.Scatter(x=rounds_x, y=i_accs, mode="lines+markers",
                                        name="Insomnia Acc", line=dict(color="#c084fc", width=2),
                                        marker=dict(size=8)), row=1, col=1)
            fig_fl.add_trace(go.Scatter(x=rounds_x, y=losses, mode="lines+markers",
                                        name="Loss", line=dict(color="#f472b6", width=2),
                                        marker=dict(size=8)), row=1, col=2)
            fig_fl.update_layout(height=350, **PLOT_LAYOUT)
            st.plotly_chart(fig_fl, use_container_width=True)

            # log table
            st.markdown('<div class="section-header">📋 Round Log</div>', unsafe_allow_html=True)
            df_log = pd.DataFrame(round_log)
            st.dataframe(df_log.style.background_gradient(cmap="Purples", subset=["avg_quality_acc"]),
                         use_container_width=True)
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center;padding:3rem;">
              <div style="font-size:3rem;">⏳</div>
              <div style="color:#64748b;margin-top:1rem;">
                No training rounds detected yet.<br>
                Start the server and clients, then refresh.
              </div>
            </div>
            """, unsafe_allow_html=True)

    # ── live log box ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📟 Live Log</div>', unsafe_allow_html=True)
    if round_log:
        log_lines = []
        for r in round_log:
            log_lines.append(
                f"[Round {r['round']:2d}] {r['timestamp']}  "
                f"clients={r['num_clients']}  "
                f"loss={r['avg_loss']:.4f}  "
                f"quality_acc={r['avg_quality_acc']:.4f}  "
                f"insomnia_acc={r['avg_insomnia_acc']:.4f}"
            )
        st.markdown(f'<div class="log-box">' + "\n".join(log_lines) + "</div>",
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="log-box">Waiting for training to start …</div>',
                    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab_analysis:
    st.markdown('<div class="section-header">📈 Sleep Health Data Analysis</div>',
                unsafe_allow_html=True)

    @st.cache_data
    def load_raw():
        try:
            df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
            df = df.drop(columns=["Person ID"], errors="ignore")
            df = df.copy()
            df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None")
            bp = df["Blood Pressure"].str.split("/", expand=True)
            df["BP_Systolic"]  = pd.to_numeric(bp[0], errors="coerce")
            df["BP_Diastolic"] = pd.to_numeric(bp[1], errors="coerce")
            df["Sleep Quality Label"] = df["Quality of Sleep"].apply(
                lambda x: "Good" if x >= 7 else "Poor")
            return df
        except Exception:
            return pd.DataFrame()

    df_raw = load_raw()

    if df_raw.empty:
        st.warning("Dataset not found. Make sure Sleep_health_and_lifestyle_dataset.csv is present.")
    else:
        # ── row 1: scatter plots ───────────────────────────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            fig1 = px.scatter(
                df_raw, x="Stress Level", y="Sleep Duration",
                color="Sleep Quality Label",
                color_discrete_map={"Good": "#818cf8", "Poor": "#f87171"},
                title="Sleep Duration vs Stress Level",
            )
            fig1.update_layout(**PLOT_LAYOUT)
            st.plotly_chart(fig1, use_container_width=True)
            st.markdown('<div class="insight-box">💡 <b>Insight:</b> Higher stress levels correlate with shorter sleep duration, reducing overall sleep quality.</div>', unsafe_allow_html=True)

        with col2:
            fig2 = px.scatter(
                df_raw, x="Heart Rate", y="Quality of Sleep",
                color="Sleep Quality Label",
                color_discrete_map={"Good": "#818cf8", "Poor": "#f87171"},
                title="Sleep Quality vs Heart Rate",
            )
            fig2.update_layout(**PLOT_LAYOUT)
            st.plotly_chart(fig2, use_container_width=True)
            st.markdown('<div class="insight-box">💡 <b>Insight:</b> Elevated resting heart rate is associated with poorer sleep quality scores.</div>', unsafe_allow_html=True)

        # ── row 2: box + bar ───────────────────────────────────────────────────
        col3, col4 = st.columns(2)
        with col3:
            fig3 = px.box(
                df_raw, x="Sleep Quality Label", y="Physical Activity Level",
                color="Sleep Quality Label",
                color_discrete_map={"Good": "#818cf8", "Poor": "#f87171"},
                title="Physical Activity vs Sleep Quality",
            )
            fig3.update_layout(**PLOT_LAYOUT)
            st.plotly_chart(fig3, use_container_width=True)
            st.markdown('<div class="insight-box">💡 <b>Insight:</b> People with good sleep quality tend to have higher physical activity levels.</div>', unsafe_allow_html=True)

        with col4:
            disorder_counts = df_raw["Sleep Disorder"].value_counts().reset_index()
            disorder_counts.columns = ["Disorder", "Count"]
            fig4 = px.bar(
                disorder_counts, x="Disorder", y="Count",
                color="Disorder",
                color_discrete_sequence=["#818cf8", "#c084fc", "#f472b6"],
                title="Sleep Disorder Distribution",
            )
            fig4.update_layout(**PLOT_LAYOUT)
            st.plotly_chart(fig4, use_container_width=True)

        # ── correlation heatmap ────────────────────────────────────────────────
        st.markdown('<div class="section-header">🌡️ Correlation Heatmap</div>',
                    unsafe_allow_html=True)
        num_cols = ["Age", "Sleep Duration", "Quality of Sleep",
                    "Physical Activity Level", "Stress Level",
                    "Heart Rate", "Daily Steps", "BP_Systolic", "BP_Diastolic"]
        corr = df_raw[num_cols].corr()
        fig_heat = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, title="Feature Correlation Matrix",
        )
        fig_heat.update_layout(**PLOT_LAYOUT, height=500)
        st.plotly_chart(fig_heat, use_container_width=True)

        # ── trend: stress vs quality by occupation ─────────────────────────────
        st.markdown('<div class="section-header">📉 Stress & Sleep Quality by Occupation</div>',
                    unsafe_allow_html=True)
        occ_grp = df_raw.groupby("Occupation").agg(
            avg_stress=("Stress Level", "mean"),
            avg_quality=("Quality of Sleep", "mean"),
            count=("Occupation", "count"),
        ).reset_index().sort_values("avg_stress", ascending=False)

        fig_occ = make_subplots(specs=[[{"secondary_y": True}]])
        fig_occ.add_trace(go.Bar(x=occ_grp["Occupation"], y=occ_grp["avg_stress"],
                                  name="Avg Stress", marker_color="#f87171", opacity=0.8))
        fig_occ.add_trace(go.Scatter(x=occ_grp["Occupation"], y=occ_grp["avg_quality"],
                                      name="Avg Sleep Quality", mode="lines+markers",
                                      line=dict(color="#818cf8", width=2), marker=dict(size=8)),
                           secondary_y=True)
        fig_occ.update_layout(title="Stress Level & Sleep Quality by Occupation", **PLOT_LAYOUT)
        st.plotly_chart(fig_occ, use_container_width=True)

        # ── feature importance (correlation-based) ─────────────────────────────
        st.markdown('<div class="section-header">🎯 Feature Importance (Correlation with Sleep Quality)</div>',
                    unsafe_allow_html=True)
        feat_imp = corr["Quality of Sleep"].drop("Quality of Sleep").abs().sort_values(ascending=True)
        fig_imp = go.Figure(go.Bar(
            x=feat_imp.values, y=feat_imp.index, orientation="h",
            marker=dict(
                color=feat_imp.values,
                colorscale="Purples",
                showscale=True,
            )
        ))
        fig_imp.update_layout(title="Feature Importance (|Correlation| with Sleep Quality)",
                               **PLOT_LAYOUT, height=400)
        st.plotly_chart(fig_imp, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    st.markdown('<div class="section-header">🔮 Sleep Health Risk Predictor</div>',
                unsafe_allow_html=True)

    # ── input form ────────────────────────────────────────────────────────────
    with st.form("predict_form"):
        st.markdown("**Enter your health metrics:**")
        col1, col2, col3 = st.columns(3)

        with col1:
            gender       = st.selectbox("Gender", ["Male", "Female"])
            age          = st.slider("Age", 18, 80, 35)
            occupation   = st.selectbox("Occupation", [
                "Doctor", "Engineer", "Lawyer", "Nurse", "Teacher",
                "Accountant", "Salesperson", "Software Engineer", "Scientist", "Manager"
            ])

        with col2:
            sleep_dur    = st.slider("Sleep Duration (hrs)", 4.0, 10.0, 7.0, 0.1)
            stress       = st.slider("Stress Level (1–10)", 1, 10, 5)
            phys_act     = st.slider("Physical Activity Level", 10, 100, 50)

        with col3:
            heart_rate   = st.slider("Heart Rate (bpm)", 50, 110, 72)
            daily_steps  = st.slider("Daily Steps", 1000, 15000, 7000, 500)
            bmi_cat      = st.selectbox("BMI Category", ["Normal", "Normal Weight", "Overweight", "Obese"])
            bp_sys       = st.slider("Systolic BP", 90, 180, 120)
            bp_dia       = st.slider("Diastolic BP", 60, 120, 80)

        submitted = st.form_submit_button("🔍 Predict Risk")

    if submitted:
        # ── encode inputs ──────────────────────────────────────────────────────
        gender_enc = 1 if gender == "Male" else 0
        occ_map = {
            "Accountant": 0, "Doctor": 1, "Engineer": 2, "Lawyer": 3,
            "Manager": 4, "Nurse": 5, "Sales Representative": 6,
            "Salesperson": 6, "Scientist": 7, "Software Engineer": 8, "Teacher": 9
        }
        bmi_map = {"Normal": 0, "Normal Weight": 1, "Obese": 2, "Overweight": 3}
        occ_enc = occ_map.get(occupation, 2)
        bmi_enc = bmi_map.get(bmi_cat, 0)

        raw_features = np.array([[
            gender_enc, age, occ_enc, sleep_dur,
            phys_act, stress, bmi_enc,
            heart_rate, daily_steps, bp_sys, bp_dia
        ]], dtype=np.float32)

        # ── try to load a trained model ────────────────────────────────────────
        model_path = os.path.join(RESULTS_DIR, "federated_model.pt")
        if not os.path.exists(model_path):
            model_path = os.path.join(RESULTS_DIR, "centralized_model.pt")

        prediction_available = os.path.exists(model_path)

        if prediction_available:
            try:
                torch = _load_torch()
                if torch is None:
                    raise OSError("torch unavailable")
                from model import build_model
                model = build_model()
                model.load_state_dict(torch.load(model_path, map_location="cpu"))
                model.eval()

                means = np.array([0.5, 43, 4, 7.1, 59, 5.7, 1.5, 71, 6800, 128, 84])
                stds  = np.array([0.5, 8,  3, 0.8, 21, 1.7, 0.9,  6, 2100,   9,  6])
                X_norm = (raw_features - means) / (stds + 1e-8)

                with torch.no_grad():
                    out_q, out_i = model(torch.tensor(X_norm, dtype=torch.float32))
                    prob_q = torch.softmax(out_q, dim=1).numpy()[0]
                    prob_i = torch.softmax(out_i, dim=1).numpy()[0]

                quality_pred  = int(np.argmax(prob_q))
                insomnia_pred = int(np.argmax(prob_i))
                quality_conf  = float(prob_q[quality_pred])
                insomnia_conf = float(prob_i[insomnia_pred])

            except Exception as e:
                prediction_available = False
                st.warning(f"Model inference error: {e}. Showing rule-based prediction.")

        # ── rule-based fallback ────────────────────────────────────────────────
        if not prediction_available:
            quality_pred = 1 if sleep_dur >= 7 and stress <= 5 else 0
            quality_conf = 0.75
            if stress >= 7 or sleep_dur < 6:
                insomnia_pred, insomnia_conf = 2, 0.80
            elif stress >= 5 or sleep_dur < 7:
                insomnia_pred, insomnia_conf = 1, 0.70
            else:
                insomnia_pred, insomnia_conf = 0, 0.85

        # ── risk score (0–100) ─────────────────────────────────────────────────
        risk_score = int(
            (stress / 10) * 35 +
            max(0, (7 - sleep_dur) / 3) * 30 +
            max(0, (heart_rate - 65) / 45) * 20 +
            max(0, (bp_sys - 120) / 60) * 15
        )
        risk_score = min(max(risk_score, 0), 100)

        quality_labels  = ["Poor Sleep 😴", "Good Sleep ✨"]
        insomnia_labels = ["Low Risk 🟢", "Medium Risk 🟡", "High Risk 🔴"]
        insomnia_colors = ["#4ade80", "#facc15", "#f87171"]

        # ── results display ────────────────────────────────────────────────────
        st.markdown("---")
        col_r1, col_r2, col_r3 = st.columns(3)

        with col_r1:
            badge_cls = "badge-green" if quality_pred == 1 else "badge-red"
            st.markdown(f"""
            <div class="glass-card" style="text-align:center;">
              <div class="metric-label">Sleep Quality</div>
              <div class="metric-value" style="font-size:1.6rem;">{quality_labels[quality_pred]}</div>
              <span class="badge {badge_cls}">Confidence: {quality_conf*100:.1f}%</span>
            </div>""", unsafe_allow_html=True)

        with col_r2:
            badge_map = {0: "badge-green", 1: "badge-yellow", 2: "badge-red"}
            st.markdown(f"""
            <div class="glass-card" style="text-align:center;">
              <div class="metric-label">Insomnia Risk</div>
              <div class="metric-value" style="font-size:1.6rem;">{insomnia_labels[insomnia_pred]}</div>
              <span class="badge {badge_map[insomnia_pred]}">Confidence: {insomnia_conf*100:.1f}%</span>
            </div>""", unsafe_allow_html=True)

        with col_r3:
            risk_color = "#4ade80" if risk_score < 35 else "#facc15" if risk_score < 65 else "#f87171"
            st.markdown(f"""
            <div class="glass-card" style="text-align:center;">
              <div class="metric-label">Risk Score</div>
              <div class="metric-value" style="color:{risk_color};">{risk_score}/100</div>
              <span class="badge {'badge-green' if risk_score<35 else 'badge-yellow' if risk_score<65 else 'badge-red'}">
                {'Low' if risk_score<35 else 'Medium' if risk_score<65 else 'High'} Risk
              </span>
            </div>""", unsafe_allow_html=True)

        # ── gauge chart ────────────────────────────────────────────────────────
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=risk_score,
            title={"text": "Overall Sleep Risk Score", "font": {"color": "#e2e8f0"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": risk_color},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, 35],  "color": "rgba(74,222,128,0.15)"},
                    {"range": [35, 65], "color": "rgba(250,204,21,0.15)"},
                    {"range": [65, 100],"color": "rgba(248,113,113,0.15)"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "value": risk_score},
            },
            number={"font": {"color": "#e2e8f0"}},
        ))
        fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"),
                                 height=300, margin=dict(l=30, r=30, t=60, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # ── personalised insights ──────────────────────────────────────────────
        st.markdown('<div class="section-header">💡 Personalised Recommendations</div>',
                    unsafe_allow_html=True)
        insights = []
        if stress >= 7:
            insights.append("🧘 Your stress level is high. Practice mindfulness or meditation to improve sleep quality.")
        if sleep_dur < 7:
            insights.append("🛏️ You're sleeping less than 7 hours. Aim for 7–9 hours for optimal health.")
        if phys_act < 30:
            insights.append("🏃 Low physical activity increases insomnia risk. Try 30 min of exercise daily.")
        if heart_rate > 80:
            insights.append("❤️ Elevated heart rate may indicate stress or poor cardiovascular fitness.")
        if bp_sys > 130:
            insights.append("🩺 High blood pressure is linked to sleep disorders. Consult a healthcare provider.")
        if daily_steps < 5000:
            insights.append("👟 Increase daily steps to at least 7,000–10,000 for better sleep.")
        if not insights:
            insights.append("✅ Your sleep health metrics look good! Maintain your current lifestyle.")

        for ins in insights:
            st.markdown(f'<div class="insight-box">{ins}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 – EXPLAINER
# ══════════════════════════════════════════════════════════════════════════════
with tab_explain:
    st.markdown('<div class="section-header">📚 Federated Learning Explainer</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="glass-card">
        <div class="section-header">🔗 What is Federated Learning?</div>
        Federated Learning (FL) is a machine learning paradigm where a model is
        trained across multiple decentralised devices or servers holding local data
        samples, <b>without exchanging raw data</b>.<br><br>
        <b>Key steps:</b><br>
        1. Server sends global model weights to all clients<br>
        2. Each client trains locally on private data<br>
        3. Clients send only weight updates back<br>
        4. Server aggregates updates (FedAvg)<br>
        5. Repeat for N rounds<br><br>
        <span class="badge badge-blue">Privacy</span>
        <span class="badge badge-green">Scalability</span>
        <span class="badge badge-yellow">Decentralisation</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="glass-card">
        <div class="section-header">🛡️ Privacy Attacks & Mitigations</div>
        <b>Model Inversion Attack</b><br>
        An adversary uses the model to reconstruct training data.
        <i>Mitigation:</i> Differential Privacy + SecAgg.<br><br>
        <b>Gradient Leakage (DLG)</b><br>
        Gradients can leak private training samples.
        <i>Mitigation:</i> Add Gaussian noise to gradients (DP-SGD).<br><br>
        <b>Membership Inference</b><br>
        Determine if a sample was in training data.
        <i>Mitigation:</i> Gradient clipping + noise calibration.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="glass-card">
        <div class="section-header">🔐 Differential Privacy</div>
        DP adds calibrated noise to model updates before sharing:<br><br>
        <code>w_noisy = w + N(0, σ²·I)</code><br><br>
        where σ = noise_multiplier × sensitivity (L2 clip bound).<br><br>
        <b>Privacy budget ε:</b> smaller ε = stronger privacy but lower accuracy.<br>
        This project uses σ = 0.005 (light noise) to balance privacy and utility.<br><br>
        <b>Production tools:</b><br>
        • <a href="https://opacus.ai" style="color:#818cf8;">Opacus</a> (PyTorch DP-SGD)<br>
        • TensorFlow Privacy<br>
        • PySyft
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="glass-card">
        <div class="section-header">⚖️ FedAvg Algorithm</div>
        <b>Federated Averaging (McMahan et al., 2017):</b><br><br>
        <code>w_global = Σ (n_i / N) × w_i</code><br><br>
        where:<br>
        • w_i = weights from client i<br>
        • n_i = number of samples at client i<br>
        • N = total samples across all clients<br><br>
        Weighted averaging ensures clients with more data have proportionally
        greater influence on the global model.
        </div>
        """, unsafe_allow_html=True)

    # ── architecture diagram (text-based) ─────────────────────────────────────
    st.markdown("""
    <div class="glass-card">
    <div class="section-header">🏗️ System Architecture</div>
    <pre style="color:#a5f3fc;font-size:0.8rem;line-height:1.6;">
    ┌─────────────────────────────────────────────────────────────────┐
    │                     FL SERVER (server.py)                       │
    │   • Initialises global MLP model                                │
    │   • Runs FedAvg aggregation each round                          │
    │   • Saves round metrics → results/federated_rounds.json         │
    └──────────────┬──────────────────────────────┬───────────────────┘
                   │  global weights              │  global weights
          ┌────────▼────────┐           ┌─────────▼────────┐
          │  CLIENT 1       │           │  CLIENT 2/3/…    │
          │  client.py      │           │  client.py       │
          │  Private data   │           │  Private data    │
          │  Local training │           │  Local training  │
          │  DP noise added │           │  DP noise added  │
          └────────┬────────┘           └─────────┬────────┘
                   │  noisy weights               │  noisy weights
                   └──────────────┬───────────────┘
                                  │
                    ┌─────────────▼──────────────┐
                    │  STREAMLIT DASHBOARD        │
                    │  app.py                     │
                    │  • Live training monitor    │
                    │  • Data analysis charts     │
                    │  • Risk prediction UI       │
                    └────────────────────────────┘
    </pre>
    </div>
    """, unsafe_allow_html=True)
