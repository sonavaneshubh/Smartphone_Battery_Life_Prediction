from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import APP_TITLE, TARGET_COLUMN
from src.data_loader import (
    get_actual_vs_predicted,
    get_devices,
    get_final_metrics,
    get_model,
    get_model_comparison,
    get_processed_data,
    get_sessions,
    get_unseen_predictions,
    get_unseen_validation,
)
from src.prediction import (
    build_input_frame,
    check_range_coverage,
    estimate_life_minutes,
    format_duration,
    predict_drain,
    validate_inputs,
)

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="ðŸ”‹",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_css() -> None:
    st.markdown(
        """
<style>
:root {
  --card: rgba(18, 28, 48, 0.78);
  --card-border: rgba(88, 166, 255, 0.18);
  --text: #e8eefc;
  --muted: #9fb0d0;
  --accent: #3dd6ff;
  --accent2: #7c5cff;
}
.block-container {padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1400px;}
[data-testid="stHorizontalBlock"] {gap: 0.9rem;}
.stApp {
  background: radial-gradient(1200px 600px at 10% -10%, rgba(61,214,255,0.18), transparent 60%),
              radial-gradient(900px 500px at 90% 0%, rgba(124,92,255,0.18), transparent 60%),
              linear-gradient(180deg, #0a1120 0%, #0e1730 100%);
  color: var(--text);
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(10,18,34,0.98) 0%, rgba(15,24,44,0.98) 100%);
  border-right: 1px solid rgba(88,166,255,0.12);
}
.hero {
  padding: 28px 28px 22px 28px;
  border-radius: 20px;
  background: linear-gradient(135deg, rgba(61,214,255,0.16), rgba(124,92,255,0.14));
  border: 1px solid rgba(88,166,255,0.22);
  box-shadow: 0 10px 40px rgba(0,0,0,0.25);
  margin-bottom: 1rem;
  animation: fadeIn 0.6s ease-out;
}
.hero h1 {margin:0; font-size:2.1rem; color:#f4f8ff; line-height:1.2;}
.hero p {margin:8px 0 0 0; color:var(--muted); font-size:1.0rem; max-width: 900px;}
.hero-badge {display:inline-block; margin-top:12px; padding:6px 12px; border-radius:999px; background:rgba(61,214,255,0.12); border:1px solid rgba(61,214,255,0.25); color:#bfefff; font-size:0.8rem;}
.card {
  background: var(--card);
  border: 1px solid var(--card-border);
  border-radius: 16px;
  padding: 18px 18px;
  box-shadow: 0 8px 24px rgba(0,0,0,0.18);
  backdrop-filter: blur(8px);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
  height: 100%;
}
.card:hover { transform: translateY(-2px); box-shadow: 0 12px 28px rgba(0,0,0,0.24); }
.metric-label {color: var(--muted); font-size:0.82rem; margin-bottom:4px; text-transform:uppercase; letter-spacing:0.04em;}
.metric-value {color: #f6f9ff; font-size:1.65rem; font-weight:700; line-height:1.1; word-break:break-word;}
.metric-sub {color: #9cc7ff; font-size:0.8rem; margin-top:6px;}
.section-head {margin: 0.2rem 0 0.75rem 0;}
.section-head h3 {margin:0; font-size:1.15rem; color:#f1f6ff;}
.section-head p {margin:4px 0 0 0; color:var(--muted); font-size:0.9rem;}
.result-card {
  padding: 22px;
  border-radius: 18px;
  background: linear-gradient(135deg, rgba(53,208,127,0.16), rgba(61,214,255,0.10));
  border: 1px solid rgba(53,208,127,0.35);
  box-shadow: 0 10px 30px rgba(0,0,0,0.2);
  animation: reveal 0.45s ease-out;
}
.small-note {color: var(--muted); font-size:0.9rem;}
.stButton > button {
  background: linear-gradient(90deg, #1f9eff, #7c5cff);
  color: white;
  border: 0;
  border-radius: 10px;
  padding: 0.75rem 1.2rem;
  font-weight: 600;
  min-height: 44px;
}
.stButton > button:hover { filter: brightness(1.06); }
div[data-testid="stMetric"] {
  background: rgba(18,28,48,0.72);
  border: 1px solid rgba(88,166,255,0.18);
  border-radius: 14px;
  padding: 12px 16px;
}
div[data-testid="stPlotlyChart"] {border-radius: 14px; overflow:hidden;}
div[data-testid="stDataFrame"] {border-radius: 12px; overflow:hidden;}
@media (max-width: 768px) {
  .block-container {padding-left: 0.9rem; padding-right: 0.9rem; padding-top: 0.6rem;}
  .hero {padding: 20px 16px; border-radius: 16px;}
  .hero h1 {font-size: 1.55rem;}
  .hero p {font-size: 0.94rem;}
  .metric-value {font-size: 1.35rem;}
  .card {padding: 14px;}
  [data-testid="stHorizontalBlock"] {gap: 0.65rem;}
  div[data-testid="stMetric"] {padding: 10px 12px;}
  .stButton > button {width: 100%;}
  .result-card {padding: 16px;}
  [data-testid="column"] {min-width: calc(50% - 0.65rem) !important; flex: 1 1 calc(50% - 0.65rem) !important;}
}
@media (max-width: 480px) {
  [data-testid="column"] {min-width: 100% !important; flex: 1 1 100% !important;}
  .hero h1 {font-size: 1.4rem;}
  .metric-value {font-size: 1.25rem;}
}
@keyframes fadeIn { from {opacity:0; transform: translateY(6px);} to {opacity:1; transform: translateY(0);} }
@keyframes reveal { from {opacity:0; transform: scale(0.98);} to {opacity:1; transform: scale(1);} }
@media (prefers-reduced-motion: reduce) {
  .hero, .result-card, .card { animation: none; transition: none; }
}
</style>
""",
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""
    return f'<div class="card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div>{sub_html}</div>'


def section_header(title: str, subtitle: str = "") -> None:
    sub = f'<p>{subtitle}</p>' if subtitle else ""
    st.markdown(f'<div class="section-head"><h3>{title}</h3>{sub}</div>', unsafe_allow_html=True)


def safe_load():
    errors = []
    model = processed = devices = metrics = comparison = unseen = avp = unseen_pred = sessions = None
    try:
        model = get_model()
    except Exception as e:
        errors.append(f"Model: {e}")
    try:
        processed = get_processed_data()
    except Exception as e:
        errors.append(f"Processed data: {e}")
    try:
        devices = get_devices()
    except Exception as e:
        errors.append(f"Devices data: {e}")
    try:
        metrics = get_final_metrics()
        comparison = get_model_comparison()
        unseen = get_unseen_validation()
        avp = get_actual_vs_predicted()
        unseen_pred = get_unseen_predictions()
        sessions = get_sessions()
    except Exception as e:
        errors.append(f"Evaluation/data files: {e}")
    return {
        "model": model,
        "processed": processed,
        "devices": devices,
        "metrics": metrics,
        "comparison": comparison,
        "unseen": unseen,
        "avp": avp,
        "unseen_pred": unseen_pred,
        "sessions": sessions,
        "errors": errors,
    }


def get_model_name(model) -> str:
    if model is None:
        return "Unavailable"
    try:
        if hasattr(model, "named_steps") and "model" in model.named_steps:
            return type(model.named_steps["model"]).__name__
    except Exception:
        pass
    return type(model).__name__


def get_metric_value(metrics_df: pd.DataFrame | None, name: str) -> float | None:
    if metrics_df is None or metrics_df.empty:
        return None
    row = metrics_df.loc[metrics_df["Metric"].astype(str).str.lower() == name.lower()]
    if row.empty:
        return None
    try:
        return float(row["Value"].iloc[0])
    except Exception:
        return None


def plotly_dark(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dbe7ff",
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.08)")
    return fig


def render_overview(ctx):
    processed = ctx["processed"]
    devices = ctx["devices"]
    metrics = ctx["metrics"]
    model = ctx["model"]
    st.markdown(
        f"""
        <div class="hero">
          <h1>ðŸ”‹ {APP_TITLE}</h1>
          <p>Predict smartphone battery drain and estimate remaining life using a trained machine learning model. Built for transparent, data-driven battery insights.</p>
          <div class="hero-badge">Professional ML Dashboard • Mobile Responsive • Real Model Artifacts</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    total_records = len(processed) if processed is not None else 0
    device_count = len(devices) if devices is not None else 0
    model_name = get_model_name(model)
    r2 = get_metric_value(metrics, "R2 Score")
    with c1:
        st.markdown(metric_card("Dataset Records", f"{total_records}", "Processed samples"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Smartphones", f"{device_count}", "Original device profiles"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Selected Model", model_name.replace("Regressor", ""), "Loaded from saved pipeline"), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("Test RÂ²", f"{r2:.4f}" if r2 is not None else "N/A", "Held-out session test"), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.4, 1])
    with left:
        section_header("Key Battery Insights", "What the dataset suggests about drain behavior")
        if processed is not None and not processed.empty:
            avg_drain = processed[TARGET_COLUMN].mean()
            max_drain = processed[TARGET_COLUMN].max()
            min_drain = processed[TARGET_COLUMN].min()
            high_net = processed.groupby("network_type")[TARGET_COLUMN].mean().sort_values(ascending=False)
            top_net = high_net.index[0] if not high_net.empty else "N/A"
            st.markdown(
                f"""
<div class="card">
<ul>
<li>Average observed drain: <b>{avg_drain:.2f}% per hour</b> (range {min_drain:.2f}â€“{max_drain:.2f}%/hr).</li>
<li>Highest average drain by network type in data: <b>{top_net}</b>.</li>
<li>Predictions are most reliable for conditions similar to the original 3-device dataset.</li>
<li>Model target: <b>battery drain (%/hour)</b>; remaining time is a derived estimate.</li>
</ul>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.info("Processed dataset unavailable.")
    with right:
        section_header("Workspace Guide", "Where to go next")
        st.markdown(
            """
<div class="card">
<p><b>Battery Life Prediction</b> â€” enter device & usage conditions to estimate drain and remaining time.</p>
<p><b>Data Analytics</b> â€” explore distributions, correlations, and missing values.</p>
<p><b>Model Performance</b> â€” review actual evaluation metrics and validation results.</p>
<p><b>About Project</b> â€” workflow, stack, and limitations.</p>
</div>
""",
            unsafe_allow_html=True,
        )

    if processed is not None and not processed.empty:
        section_header("Quick Analytics", "Snapshot of target and network impact")
        a, b = st.columns(2)
        with a:
            fig = px.histogram(processed, x=TARGET_COLUMN, nbins=20, title="Battery Drain Distribution (%/hr)", color_discrete_sequence=["#3dd6ff"])
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        with b:
            agg = processed.groupby("network_type")[TARGET_COLUMN].mean().reset_index().sort_values(TARGET_COLUMN, ascending=False)
            fig = px.bar(agg, x="network_type", y=TARGET_COLUMN, title="Average Drain by Network Type", color=TARGET_COLUMN, color_continuous_scale=["#3dd6ff", "#7c5cff"])
            st.plotly_chart(plotly_dark(fig), use_container_width=True)

    st.caption("Tip: Use the sidebar to switch pages. Predictions assume conditions remain roughly constant.")


def render_prediction(ctx):
    section_header("Battery Life Prediction", "Enter device specs and usage conditions to estimate drain and remaining time")
    
    model = ctx["model"]
    devices = ctx["devices"]
    processed = ctx["processed"]
    if model is None or processed is None or devices is None:
        st.error("Prediction is unavailable because required files failed to load.")
        return

    network_options = sorted(processed["network_type"].dropna().astype(str).unique().tolist())
    mode = st.radio("Input mode", ["Predefined Smartphone", "Custom Smartphone"], horizontal=True)

    with st.form("prediction_form"):
        st.markdown("#### Device Profile")
        if mode == "Predefined Smartphone":
            device_names = devices["device_model"].astype(str).tolist()
            selected = st.selectbox("Smartphone model", device_names, index=0)
            row = devices.loc[devices["device_model"] == selected].iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Battery Capacity", f"{float(row['battery_rated_capacity_mah']):.0f} mAh")
            c2.metric("Battery Health (SOH)", f"{float(row['battery_health_soh_pct']):.0f}%")
            c3.metric("Cycle Count", f"{int(row['cycle_count'])}")
            capacity = float(row["battery_rated_capacity_mah"])
            health = float(row["battery_health_soh_pct"])
            phone_label = str(selected)
        else:
            phone_label = st.text_input("Custom device label (for display only)", "Custom Smartphone")
            c1, c2 = st.columns(2)
            capacity = c1.number_input("Battery rated capacity (mAh)", min_value=1000, max_value=15000, value=5000, step=100)
            health = c2.slider("Battery health / SOH (%)", min_value=50, max_value=100, value=95)
            st.warning("Custom-device predictions are experimental. The model was trained on 3 original devices only.")

        st.markdown("#### Usage Conditions")
        c1, c2 = st.columns(2)
        with c1:
            current = st.slider("Current battery level (%)", 0, 100, 75)
            brightness = st.slider("Screen brightness (%)", 0, 100, 50)
            cpu = st.slider("CPU utilization (%)", 0.0, 100.0, 25.0, 0.5)
            temperature = st.number_input("Battery temperature (Â°C)", min_value=-10.0, max_value=80.0, value=30.0, step=0.5)
        with c2:
            apps = st.number_input("Background app count (proxy)", min_value=0, max_value=100, value=3, step=1)
            network = st.selectbox("Network type", network_options, index=0)
            gps = st.selectbox("Location services", ["OFF", "ON"], index=0)
            threshold = st.slider("Minimum battery threshold (%)", 0, 30, 10)

        st.caption("Network options are limited to categories present in the dataset. Remaining time assumes constant conditions.")
        submitted = st.form_submit_button("Predict Battery Life", type="primary", use_container_width=True)

    if not submitted:
        return

    payload = {
        "battery_rated_capacity_mah": capacity,
        "battery_health_soh_pct": health,
        "brightness_pct": brightness,
        "battery_temp_c": temperature,
        "cpu_util_pct": cpu,
        "background_app_count_proxy": int(apps),
        "network_type": network,
        "location_service_01": 1 if gps == "ON" else 0,
    }
    validation = validate_inputs(payload, processed, network_options)
    if not validation.ok:
        for err in validation.errors:
            st.error(err)
        return
    for warn in validation.warnings:
        st.warning(warn)

    if current <= threshold:
        st.warning("Current battery is already at or below the selected threshold. Remaining time to threshold is 0 minutes.")
        return

    input_df = build_input_frame(model, validation.cleaned)
    range_warnings = check_range_coverage(input_df, processed)

    with st.spinner("Running model prediction..."):
        try:
            drain = predict_drain(model, input_df)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            return

    minutes = estimate_life_minutes(float(current), float(threshold), drain)
    hours_txt = format_duration(minutes)
    st.markdown(
        f"""
<div class="result-card">
  <h3 style="margin-top:0;color:#ecfff6;">Prediction Result â€” {phone_label}</h3>
  <p style="color:#d7efe7;margin-bottom:0;">Estimated under approximately constant usage conditions.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Drain", f"{drain:.2f} %/hr")
    m2.metric("Estimated Time to Threshold", hours_txt)
    m3.metric("Threshold", f"{threshold}%")
    st.progress(int(current), text=f"Current battery: {current}%")

    # Discharge projection
    remaining_hours = max(0.0, (current - threshold) / drain)
    max_h = max(1.0, remaining_hours * 1.15)
    t = np.linspace(0, max_h, 120)
    level = np.clip(current - drain * t, 0, 100)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=level, mode="lines", name="Estimated battery level", line=dict(color="#35d07f", width=3)))
    fig.add_trace(go.Scatter(x=[0, max_h], y=[threshold, threshold], mode="lines", name="Threshold", line=dict(color="#ff7b7b", width=2, dash="dash")))
    fig.add_vline(x=remaining_hours, line_width=1, line_dash="dot", line_color="#9cc7ff")
    fig.add_annotation(x=remaining_hours, y=threshold, text="Estimated threshold time", showarrow=True, arrowhead=2, ax=30, ay=-40)
    fig.update_layout(title="Estimated Battery Discharge Projection", xaxis_title="Time (hours)", yaxis_title="Battery level (%)", yaxis_range=[0, 100])
    st.plotly_chart(plotly_dark(fig), use_container_width=True)

    if range_warnings:
        st.warning("Some inputs are outside observed dataset ranges:\n\n- " + "\n- ".join(range_warnings))

    # Range extension notice
    obs_low = float(processed["current_battery_pct"].min())
    obs_high = float(processed["current_battery_pct"].max())
    if current > obs_high or current < obs_low or threshold < obs_low or threshold > obs_high:
        st.info(f"Projection extends beyond observed starting battery range ({obs_low:.1f}%â€“{obs_high:.1f}%). Treat as an estimate.")

    with st.expander("See model input (exact features sent to pipeline)"):
        st.dataframe(input_df, use_container_width=True, hide_index=True)
    st.caption("Explanation: the ML model predicts drain rate (%/hour) from device and usage features. Time is calculated as (current âˆ’ threshold) / drain.")


def render_analytics(ctx):
    section_header("Data Analytics", "Explore patterns, relationships, and data quality")
    processed = ctx["processed"]
    if processed is None or processed.empty:
        st.error("Processed dataset is unavailable.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(processed)}")
    c2.metric("Columns", f"{len(processed.columns)}")
    c3.metric("Missing Values", f"{int(processed.isna().sum().sum())}")
    c4.metric("Sessions", f"{processed['scenario_id'].nunique() if 'scenario_id' in processed.columns else 'N/A'}")
    numeric_cols = processed.select_dtypes(include=np.number).columns.tolist()
    tab1, tab2, tab3, tab4 = st.tabs(["Distributions", "Relationships", "Correlation & Missingness", "Summary Stats"])
    with tab1:
        a, b = st.columns(2)
        with a:
            fig = px.histogram(processed, x=TARGET_COLUMN, nbins=20, marginal="box", title="Target: Battery Drain (%/hr)", color_discrete_sequence=["#3dd6ff"])
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        with b:
            feat = st.selectbox("Feature distribution", [c for c in numeric_cols if c != TARGET_COLUMN], index=0)
            fig = px.histogram(processed, x=feat, nbins=20, title=f"Distribution: {feat}", color_discrete_sequence=["#7c5cff"])
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        c, d = st.columns(2)
        with c:
            fig = px.box(processed, x="network_type", y=TARGET_COLUMN, color="network_type", title="Drain by Network Type")
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        with d:
            fig = px.box(processed, x="device_id", y=TARGET_COLUMN, color="device_id", title="Drain by Device ID")
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
    with tab2:
        a, b = st.columns(2)
        with a:
            xfeat = st.selectbox("X-axis", [c for c in numeric_cols if c != TARGET_COLUMN], index=2, key="xrel")
            fig = px.scatter(processed, x=xfeat, y=TARGET_COLUMN, color="network_type", hover_data=["device_id", "scenario_id"], title=f"{xfeat} vs Battery Drain")
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        with b:
            x2 = st.selectbox("Compare feature", [c for c in numeric_cols if c != TARGET_COLUMN], index=4, key="xrel2")
            fig = px.scatter(processed, x=x2, y=TARGET_COLUMN, color="device_id", size="brightness_pct", title=f"{x2} vs Battery Drain (size=brightness)", hover_data=["network_type"])
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        fig = px.scatter_matrix(processed, dimensions=["brightness_pct","cpu_util_pct","battery_temp_c","background_app_count_proxy",TARGET_COLUMN], color="network_type", title="Feature Relationships (selected)")
        fig.update_traces(diagonal_visible=False)
        st.plotly_chart(plotly_dark(fig), use_container_width=True)
    with tab3:
        corr = processed[numeric_cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", origin="lower", title="Correlation Heatmap (Numeric Features)")
        st.plotly_chart(plotly_dark(fig), use_container_width=True)
        miss = processed.isna().sum().reset_index()
        miss.columns = ["column", "missing_count"]
        miss["missing_pct"] = (miss["missing_count"] / len(processed) * 100).round(2)
        fig = px.bar(miss, x="column", y="missing_count", title="Missing Values by Column", color="missing_count", color_continuous_scale=["#35d07f","#ffb86b"])
        st.plotly_chart(plotly_dark(fig), use_container_width=True)
        st.dataframe(miss, use_container_width=True, hide_index=True)
    with tab4:
        st.dataframe(processed.describe(include="all").T, use_container_width=True)
        st.dataframe(processed.head(50), use_container_width=True, hide_index=True)
        st.download_button("Download processed CSV", data=processed.to_csv(index=False), file_name="processed_battery_data.csv", mime="text/csv")


def render_model_performance(ctx):
    section_header("Model Performance", "Saved evaluation metrics and diagnostic plots")
    metrics = ctx["metrics"]
    comparison = ctx["comparison"]
    unseen = ctx["unseen"]
    avp = ctx["avp"]
    unseen_pred = ctx["unseen_pred"]
    model = ctx["model"]
    if model is not None:
        st.markdown(f'<div class="card"><b>Loaded model:</b> {get_model_name(model)} (scikit-learn Pipeline with preprocessing + regressor)</div>', unsafe_allow_html=True)
        st.write("")
    if metrics is None and comparison is None and unseen is None:
        st.warning("No evaluation files were found. Add metrics CSVs to the models/ folder to display performance.")
        return
    if metrics is not None:
        st.markdown("#### Final Model Metrics (Held-out Session Test)")
        cols = st.columns(len(metrics))
        for i, row in metrics.iterrows():
            label = str(row["Metric"])
            val = row["Value"]
            fmt = f"{val:.4f}" if isinstance(val, (int, float, np.floating)) else str(val)
            cols[i % len(cols)].metric(label, fmt)
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        st.caption("Metrics are loaded from saved evaluation artifacts (not recomputed on the full dataset in-app).")
    if comparison is not None and not comparison.empty:
        st.markdown("#### Model Comparison (Grouped Cross-Validation)")
        fmt_cols = {c: "{:.4f}" for c in ["MAE","MSE","RMSE","R2 Score"] if c in comparison.columns}
        st.dataframe(comparison.style.format(fmt_cols), use_container_width=True)
        a,b = st.columns(2)
        with a:
            fig = px.bar(comparison, x="Model", y=["MAE","RMSE"], barmode="group", title="Error Metrics by Model (lower is better)")
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        with b:
            fig = px.bar(comparison, x="Model", y="R2 Score", title="R2 by Model (higher is better)", color="R2 Score", color_continuous_scale=["#ff7b7b","#35d07f"])
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
    a,b = st.columns(2)
    with a:
        st.markdown("#### Actual vs Predicted (Held-out Test)")
        if avp is not None and not avp.empty:
            fig = px.scatter(avp, x="Actual Battery Drain", y="Predicted Battery Drain", title="Actual vs Predicted Drain (%/hr)", color="Error", color_continuous_scale="RdBu_r", hover_data=["Error"])
            minv = float(min(avp["Actual Battery Drain"].min(), avp["Predicted Battery Drain"].min()))
            maxv = float(max(avp["Actual Battery Drain"].max(), avp["Predicted Battery Drain"].max()))
            fig.add_trace(go.Scatter(x=[minv,maxv], y=[minv,maxv], mode="lines", name="Ideal", line=dict(color="#ffffff", dash="dash")))
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        else:
            st.info("actual_vs_predicted.csv not found.")
    with b:
        st.markdown("#### Residual Analysis")
        if avp is not None and not avp.empty:
            resid = avp["Actual Battery Drain"] - avp["Predicted Battery Drain"]
            fig = px.scatter(x=avp["Predicted Battery Drain"], y=resid, labels={"x":"Predicted Drain (%/hr)","y":"Residual (Actual - Predicted)"}, title="Residuals vs Predicted")
            fig.add_hline(y=0, line_dash="dash", line_color="#ffb86b")
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
            fig2 = px.histogram(resid, nbins=15, title="Residual Distribution", color_discrete_sequence=["#7c5cff"])
            st.plotly_chart(plotly_dark(fig2), use_container_width=True)
        else:
            st.info("Residual plot unavailable (missing actual_vs_predicted.csv).")
    st.markdown("#### Unseen Device Validation (Leave-One-Device-Out)")
    if unseen is not None and not unseen.empty:
        fmt_cols = {c: "{:.4f}" for c in ["MAE","MSE","RMSE","R2 Score"] if c in unseen.columns}
        st.dataframe(unseen.style.format(fmt_cols), use_container_width=True)
        a,b = st.columns(2)
        with a:
            fig = px.bar(unseen, x="Smartphone", y=["MAE","RMSE"], barmode="group", title="Unseen-Device Error (lower is better)")
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        with b:
            fig = px.bar(unseen, x="Smartphone", y="R2 Score", title="Unseen-Device R2", color="R2 Score", color_continuous_scale=["#ffb86b","#35d07f"])
            st.plotly_chart(plotly_dark(fig), use_container_width=True)
        if "R2 Score" in unseen.columns:
            st.metric("Mean Unseen-Device R2", f"{float(unseen['R2 Score'].mean()):.4f}")
        st.caption("Exploratory leave-one-device-out validation within the original dataset; not external validation. R2 is not percentage accuracy.")
    else:
        st.info("unseen_device_validation.csv not found.")
    if unseen_pred is not None and not unseen_pred.empty:
        with st.expander("Unseen-device prediction rows"):
            st.dataframe(unseen_pred.head(100), use_container_width=True, hide_index=True)


def render_about(ctx):
    section_header("About This Project", "Objective, workflow, stack, and limitations")
    devices = ctx["devices"]
    processed = ctx["processed"]
    dev_n = len(devices) if devices is not None else "N/A"
    rec_n = len(processed) if processed is not None else "N/A"
    sess_n = processed['scenario_id'].nunique() if processed is not None and 'scenario_id' in processed.columns else "N/A"
    st.markdown('''<div class="card"><h4>Project Objective</h4><p>Build a transparent machine learning application that predicts smartphone battery drain (% per hour) from device characteristics and usage conditions, then estimates remaining battery life to a user-selected threshold.</p>
<h4>Problem Statement</h4><p>Battery life varies with hardware health, screen brightness, CPU load, temperature, network type, and background activity. Users need an explainable estimate grounded in observed data rather than a black-box guess.</p></div>''', unsafe_allow_html=True)
    st.write("")
    a,b = st.columns(2)
    with a:
        st.markdown("#### Dataset Description")
        st.markdown(f'''<div class="card"><ul>
<li><b>Source workbook:</b> <code>data/raw/data.xlsx</code> (sheets: devices, sessions, samples)</li>
<li><b>Devices:</b> {dev_n}</li>
<li><b>Test sessions:</b> {sess_n}</li>
<li><b>Processed modeling rows:</b> {rec_n}</li>
<li><b>Target:</b> <code>battery_drain_pct_per_hour</code></li>
<li><b>Key features:</b> capacity, SOH, brightness, temperature, CPU, background app proxy, network type, location service</li>
</ul></div>''', unsafe_allow_html=True)
    with b:
        st.markdown("#### ML Workflow")
        st.markdown('''<div class="card"><ol>
<li>Collect device specs and battery usage sessions.</li>
<li>Preprocess and engineer modeling features.</li>
<li>Train regression models with grouped validation by session/device.</li>
<li>Evaluate with MAE/RMSE/R2 and unseen-device checks.</li>
<li>Serve predictions via Streamlit with saved pipeline.</li>
</ol></div>''', unsafe_allow_html=True)
    st.markdown("#### Algorithms & Technology")
    c1,c2 = st.columns(2)
    with c1:
        st.markdown('''<div class="card"><b>Algorithms evaluated (from saved comparison):</b><ul>
<li>Baseline</li><li>Linear Regression</li><li>Decision Tree</li><li>Random Forest</li><li>Gradient Boosting (selected)</li>
</ul></div>''', unsafe_allow_html=True)
    with c2:
        st.markdown('''<div class="card"><b>Technology stack:</b><ul>
<li>Python, pandas, NumPy</li><li>scikit-learn (Pipeline + ColumnTransformer)</li>
<li>Streamlit UI</li><li>Plotly visualizations</li><li>joblib model serialization</li>
</ul></div>''', unsafe_allow_html=True)
    st.markdown("#### Limitations")
    st.warning(
        "- Dataset includes only 3 smartphones and limited discharge sessions; generalization to other devices is uncertain.\n"
        "- Remaining life is a mathematical estimate assuming constant conditions; real usage is dynamic.\n"
        "- The app does not retrain the model; it uses the saved pipeline artifact.\n"
        "- Unseen-device validation is exploratory (within original dataset), not external real-world validation.\n"
        "- Predictions outside observed feature ranges should be treated cautiously."
    )


def main():
    inject_css()
    ctx = safe_load()
    pages = ["Overview", "Prediction", "Analytics", "Model Performance", "About"]
    page_map = {
        "Overview": "Overview Dashboard",
        "Prediction": "Battery Life Prediction",
        "Analytics": "Data Analytics",
        "Model Performance": "Model Performance",
        "About": "About Project",
    }

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in pages:
        st.session_state["nav_page"] = "Overview"
    # Keep widget keys in sync before widgets are instantiated (avoids post-instantiation mutation errors).
    st.session_state["nav_sidebar"] = st.session_state["nav_page"]
    st.session_state["nav_top"] = st.session_state["nav_page"]

    def _sync_nav_from_sidebar():
        st.session_state["nav_page"] = st.session_state.get("nav_sidebar", "Overview")

    def _sync_nav_from_top():
        st.session_state["nav_page"] = st.session_state.get("nav_top", "Overview")

    with st.sidebar:
        st.markdown(f"### ?? {APP_TITLE}")
        st.caption("ML-powered battery drain prediction")
        st.divider()
        st.markdown("**Workspace**")
        st.radio(
            "Navigate",
            pages,
            label_visibility="collapsed",
            key="nav_sidebar",
            on_change=_sync_nav_from_sidebar,
        )
        st.divider()
        st.markdown("**Project Status**")
        st.markdown(
            f'''<div class="card">
<p style="margin:0 0 6px 0;"><b>Model:</b> {'Loaded' if ctx['model'] else 'Missing'}</p>
<p style="margin:0 0 6px 0;"><b>Dataset:</b> {'Loaded' if ctx['processed'] is not None else 'Missing'}</p>
<p style="margin:0 0 6px 0;"><b>Devices:</b> {len(ctx['devices']) if ctx['devices'] is not None else 'N/A'}</p>
<p style="margin:0;"><b>Algorithm:</b> {get_model_name(ctx['model']) if ctx['model'] is not None else 'N/A'}</p>
</div>''',
            unsafe_allow_html=True,
        )
        st.write("")
        st.caption("v2.1  Professional responsive UI")

    # Sync top widget to whichever page is active after sidebar interaction.
    st.session_state["nav_top"] = st.session_state["nav_page"]
    current_idx = pages.index(st.session_state["nav_page"])

    st.markdown('<div class="card" style="padding:14px 16px; margin-bottom: 0.8rem;">', unsafe_allow_html=True)
    nav_left, nav_right = st.columns([2.2, 1])
    with nav_left:
        st.markdown(f"**?? {APP_TITLE}**")
        st.caption("Organized workspace for prediction, analytics, and model insights")
    with nav_right:
        st.selectbox("Go to page", pages, index=current_idx, key="nav_top", on_change=_sync_nav_from_top)
    st.markdown('</div>', unsafe_allow_html=True)

    page_key = st.session_state.get("nav_page", "Overview")
    if page_key not in pages:
        page_key = "Overview"
    page = page_map[page_key]

    if ctx["errors"]:
        with st.expander("Load warnings / errors", expanded=False):
            for e in ctx["errors"]:
                st.error(e)

    if page == "Overview Dashboard":
        render_overview(ctx)
    elif page == "Battery Life Prediction":
        render_prediction(ctx)
    elif page == "Data Analytics":
        render_analytics(ctx)
    elif page == "Model Performance":
        render_model_performance(ctx)
    elif page == "About Project":
        render_about(ctx)


if __name__ == "__main__":
    main()

