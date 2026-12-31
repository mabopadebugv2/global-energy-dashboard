import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import joblib

# ---------------------------------------------------------
# Page Config & Light Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Global Energy Consumption Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.15);
        padding: 12px 16px;
        border-radius: 8px;
    }
    div[data-testid="stMetricValue"] { font-size: 1.5rem; }
    </style>
""", unsafe_allow_html=True)

st.title("⚡ Global Primary Energy Consumption Dashboard")
st.caption("Prepared for the International Energy Agency (IEA) & National Energy Planning Authorities")

# ---------------------------------------------------------
# Data & Model Loading
# ---------------------------------------------------------
@st.cache_data
def load_csv(filename):
    if os.path.exists(filename):
        return pd.read_csv(filename)
    return None

@st.cache_resource
def load_model():
    for fname in ["final_model.pkl", "final_model.joblib", "hgb_e10_model.pkl"]:
        if os.path.exists(fname):
            return joblib.load(fname), fname
    return None, None

df_energy = load_csv("energy_clean.csv")
df_proj = load_csv("projection_results.csv")
df_errors = load_csv("projection_validation_errors.csv")
model, model_fname = load_model()

# ---------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------
st.sidebar.header("Navigation")
view = st.sidebar.radio(
    "Select View",
    ["Overview", "Prediction", "Projection"]
)
st.sidebar.divider()
st.sidebar.caption("CSC4600 Data Mining Mini Project")
if model is not None:
    st.sidebar.success(f"Model loaded: `{model_fname}`")
else:
    st.sidebar.info("Model file not found (`final_model.pkl`). Live inference disabled.")

# =========================================================
# VIEW 1: OVERVIEW
# =========================================================
if view == "Overview":
    st.header("Historical Energy Consumption Overview")

    if df_energy is None:
        st.error("`energy_clean.csv` not found in the project folder.")
    else:
        st.sidebar.subheader("Overview Filters")
        all_countries = sorted(df_energy["country"].dropna().unique().tolist())
        default_countries = [c for c in ["World", "United States", "China", "Malaysia"] if c in all_countries]

        selected_countries = st.sidebar.multiselect(
            "Select Countries / Regions",
            options=all_countries,
            default=default_countries
        )

        min_year = int(df_energy["year"].min())
        max_year = int(df_energy["year"].max())
        year_range = st.sidebar.slider(
            "Select Year Range",
            min_value=min_year,
            max_value=max_year,
            value=(max(min_year, max_year - 20), max_year)
        )

        filtered = df_energy[
            (df_energy["country"].isin(selected_countries)) &
            (df_energy["year"].between(year_range[0], year_range[1]))
        ]

        latest_yr = int(filtered["year"].max()) if not filtered.empty else max_year
        latest_df = filtered[filtered["year"] == latest_yr]

        # Avoid double-counting World with individual countries in KPI
        world_latest = df_energy[(df_energy["country"] == "World") & (df_energy["year"] == latest_yr)]
        world_prev = df_energy[(df_energy["country"] == "World") & (df_energy["year"] == latest_yr - 1)]

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Selected Countries / Regions", len(selected_countries))
        with col2:
            st.metric("Latest Year in View", latest_yr)
        with col3:
            if not world_latest.empty:
                w_val = world_latest["primary_energy_consumption"].values[0]
                if not world_prev.empty:
                    p_val = world_prev["primary_energy_consumption"].values[0]
                    pct = ((w_val - p_val) / p_val) * 100
                    st.metric(f"Global Consumption ({latest_yr})", f"{w_val:,.0f} TWh", f"{pct:+.2f}% YoY")
                else:
                    st.metric(f"Global Consumption ({latest_yr})", f"{w_val:,.0f} TWh")
            else:
                total_energy = latest_df["primary_energy_consumption"].sum()
                st.metric(f"Selected Total ({latest_yr})", f"{total_energy:,.0f} TWh")
        with col4:
            if not latest_df.empty:
                non_world = latest_df[latest_df["country"] != "World"]
                if not non_world.empty:
                    top_row = non_world.loc[non_world["primary_energy_consumption"].idxmax()]
                    st.metric(f"Top Selected ({latest_yr})", top_row["country"], f"{top_row['primary_energy_consumption']:,.0f} TWh")
                else:
                    st.metric(f"Top Selected ({latest_yr})", "World")

        # Trend Line Chart
        if not filtered.empty:
            fig_line = px.line(
                filtered,
                x="year",
                y="primary_energy_consumption",
                color="country",
                title=f"Primary Energy Consumption Trend ({year_range[0]}–{year_range[1]})",
                labels={"primary_energy_consumption": "Consumption (TWh)", "year": "Year", "country": "Country / Region"}
            )
            fig_line.update_layout(hovermode="x unified", height=420, legend_title_text="")
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Select at least one country/region from the sidebar to display the trend chart.")

        # Side-by-side: Scatter Plot + Top 10 Global Bar Chart
        c_left, c_right = st.columns([3, 2])
        with c_left:
            scatter_df = latest_df[latest_df["country"] != "World"].dropna(subset=["gdp", "primary_energy_consumption"])
            if not scatter_df.empty:
                fig_scatter = px.scatter(
                    scatter_df,
                    x="gdp",
                    y="primary_energy_consumption",
                    color="country",
                    size="primary_energy_consumption",
                    size_max=45,
                    hover_name="country",
                    log_x=True,
                    title=f"GDP vs. Energy — Selected Countries ({latest_yr})",
                    labels={"gdp": "GDP (USD, log scale)", "primary_energy_consumption": "Consumption (TWh)"}
                )
                fig_scatter.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig_scatter, use_container_width=True)
            else:
                st.info("No country-level GDP data available for the selected filters.")

        with c_right:
            top10_df = (
                df_energy[(df_energy["year"] == latest_yr) & (df_energy["country"] != "World")]
                .dropna(subset=["primary_energy_consumption"])
                .nlargest(10, "primary_energy_consumption")
                .sort_values("primary_energy_consumption", ascending=True)
            )
            if not top10_df.empty:
                fig_bar = px.bar(
                    top10_df,
                    x="primary_energy_consumption",
                    y="country",
                    orientation="h",
                    title=f"Top 10 Global Consumers ({latest_yr})",
                    labels={"primary_energy_consumption": "Consumption (TWh)", "country": ""},
                    color="primary_energy_consumption",
                    color_continuous_scale="Blues"
                )
                fig_bar.update_layout(height=400, coloraxis_showscale=False)
                st.plotly_chart(fig_bar, use_container_width=True)

        with st.expander("Preview & Download Filtered Data"):
            st.dataframe(filtered.head(100), use_container_width=True)
            csv_data = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Filtered Data (CSV)",
                data=csv_data,
                file_name=f"energy_filtered_{year_range[0]}_{year_range[1]}.csv",
                mime="text/csv"
            )

# =========================================================
# VIEW 2: PREDICTION
# =========================================================
elif view == "Prediction":
    st.header("Country Energy Consumption Prediction")
    st.caption("Final Selected Model: HistGradientBoosting (Optuna-Tuned, Experiment E10)")

    # Key Model Performance Metrics (Locked Test Set: 2017–2020)
    st.subheader("Final Model Performance (Locked Test Set: 2017–2020)")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("MAE (TWh)", "25.21", "-1.90 vs. Baseline", delta_color="inverse")
    with m2:
        st.metric("RMSE (TWh)", "126.64", "-13.35 vs. Baseline", delta_color="inverse")
    with m3:
        st.metric("R² Score", "0.99858", "+0.00031 vs. Baseline")
    with m4:
        st.metric("Inference Speed", "0.0204 ms", "Model size: 122.3 KB")

    st.divider()

    # Interactive Prediction Simulator (wired to model when .pkl/.joblib exists)
    st.subheader("Simulate Country Inputs")

    c1, c2 = st.columns(2)
    with c1:
        prev_energy = st.number_input("Previous Year Energy Consumption (TWh)", min_value=0.01, value=100.0, step=10.0)
        growth_lag1 = st.number_input("Previous Year Energy Growth Rate (%)", value=2.0, step=0.1)
        growth_lag2 = st.number_input("2 Years Ago Energy Growth Rate (%)", value=1.8, step=0.1)
        population = st.number_input("Population", min_value=1, value=34_000_000, step=500_000)
    with c2:
        gdp = st.number_input("GDP (USD)", min_value=1.0, value=400_000_000_000.0, step=10_000_000_000.0)
        pop_growth = st.number_input("Population Growth Rate (%)", value=1.1, step=0.1)
        gdp_growth = st.number_input("GDP Growth Rate (%)", value=4.5, step=0.1)
        gdp_filled = st.selectbox("GDP Status", options=[0, 1], format_func=lambda x: "Reported GDP (0)" if x == 0 else "Estimated GDP (1)")

    if st.button("Predict Annual Consumption", type="primary"):
        if model is None:
            st.warning(
                "Model file not yet connected. Save your trained E10 model as `final_model.pkl` "
                "(e.g. `joblib.dump(model, 'final_model.pkl')`) in this folder to enable live predictions."
            )
        else:
            # Feature vector matching E10 HistGradientBoosting training columns
            X_input = pd.DataFrame([{
                "log_energy_lag1": np.log(prev_energy),
                "growth_lag1": growth_lag1 / 100.0,
                "growth_lag2": growth_lag2 / 100.0,
                "log_population": np.log(population),
                "log_gdp": np.log(gdp),
                "population_growth": pop_growth / 100.0,
                "gdp_growth": gdp_growth / 100.0,
                "gdp_filled": gdp_filled,
            }])
            try:
                pred_log_growth = float(model.predict(X_input)[0])
                pred_energy = prev_energy * np.exp(pred_log_growth)
                delta_twh = pred_energy - prev_energy
                delta_pct = (delta_twh / prev_energy) * 100

                r1, r2, r3 = st.columns(3)
                r1.metric("Predicted Energy Consumption", f"{pred_energy:,.2f} TWh", f"{delta_pct:+.2f}% YoY")
                r2.metric("Expected Change (TWh)", f"{delta_twh:+,.2f} TWh")
                r3.metric("Predicted Log-Growth", f"{pred_log_growth:+.4f}")
            except Exception as e:
                st.error(f"Prediction failed—check that feature names/order match the saved model. Details: {e}")

    st.divider()

    # Subgroup Breakdown (from Section 4.4)
    st.subheader("Test Error Breakdown (2017–2020)")
    tab_gdp, tab_tier = st.tabs(["Reported vs. Estimated GDP", "Country Energy Size Tiers"])

    with tab_gdp:
        df_gdp_err = pd.DataFrame({
            "GDP Status": ["Reported GDP (0)", "Estimated GDP (1)"],
            "Rows": [330, 518],
            "Log-Growth RMSE": [0.0702, 0.0983],
            "MAE (TWh)": [21.76, 27.40],
            "MAPE (%)": [4.42, 7.50]
        })
        t_left, t_right = st.columns([3, 2])
        with t_left:
            st.dataframe(df_gdp_err, use_container_width=True, hide_index=True)
            st.caption("Model accuracy is much tighter when official GDP is reported (4.42% MAPE) vs. regression-estimated GDP (7.50% MAPE).")
        with t_right:
            fig_gdp = px.bar(
                df_gdp_err, x="GDP Status", y="MAPE (%)", text="MAPE (%)",
                color="GDP Status", title="MAPE (%) by GDP Status"
            )
            fig_gdp.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_gdp.update_layout(height=280, showlegend=False, yaxis_range=[0, 9.5])
            st.plotly_chart(fig_gdp, use_container_width=True)

    with tab_tier:
        df_tier_err = pd.DataFrame({
            "Country Size Tier": ["Q1 Small", "Q2 Medium", "Q3 Large", "Q4 Very Large"],
            "Rows": [212, 212, 212, 212],
            "Log-Growth RMSE": [0.1062, 0.1084, 0.0705, 0.0574],
            "MAE (TWh)": [0.18, 2.22, 7.16, 91.27],
            "MAPE (%)": [7.91, 8.04, 5.15, 4.10]
        })
        t_left, t_right = st.columns([3, 2])
        with t_left:
            st.dataframe(df_tier_err, use_container_width=True, hide_index=True)
            st.caption("Percentage accuracy is strongest for major economies (Q4: 4.10% MAPE), while smaller energy systems show higher volatility (~8% MAPE).")
        with t_right:
            fig_tier = px.bar(
                df_tier_err, x="Country Size Tier", y="MAPE (%)", text="MAPE (%)",
                color="Country Size Tier", title="MAPE (%) by Country Size Tier"
            )
            fig_tier.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_tier.update_layout(height=280, showlegend=False, yaxis_range=[0, 10])
            st.plotly_chart(fig_tier, use_container_width=True)

    # Model Explanation
    st.subheader("Key Drivers (SHAP Analysis Summary)")
    st.write(
        "Based on SHAP analysis of the final `HistGradientBoosting` (E10) model:\n"
        "- **Top positive drivers:** `gdp_growth` and `population_growth` consistently push annual energy demand upward.\n"
        "- **Moderate drivers:** `growth_lag1` and `log_energy_lag1` capture historical momentum and scale.\n"
        "- **Lowest impact:** `log_gdp`, `growth_lag2`, `log_population`, and `gdp_filled`."
    )
    if os.path.exists("shap_summary.png"):
        st.image("shap_summary.png", caption="SHAP Summary Plot — Final HistGradientBoosting Model (E10)")

# =========================================================
# VIEW 3: PROJECTION
# =========================================================
elif view == "Projection":
    st.header("6-Year Global Energy Projection & Scenarios")

    if df_proj is None:
        st.error("`projection_results.csv` not found in the project folder.")
    else:
        scenario_map = {
            "Baseline Forecast": "baseline",
            "Faster GDP Growth (+2 pts/yr)": "gdp_faster",
            "Slower GDP Growth (-2 pts/yr)": "gdp_slower"
        }

        selected_label = st.radio(
            "Select Economic Growth Scenario",
            list(scenario_map.keys()),
            horizontal=True
        )
        selected_col = scenario_map[selected_label]

        # Key KPI comparison for final forecast year
        final_row = df_proj.iloc[-1]
        final_year = int(final_row["year"])
        baseline_final = float(final_row["baseline"])
        scenario_final = float(final_row[selected_col])
        diff_pct = ((scenario_final - baseline_final) / baseline_final) * 100

        k1, k2, k3 = st.columns(3)
        with k1:
            st.metric(
                f"Projected {final_year} ({selected_label})",
                f"{scenario_final:,.2f} TWh",
                f"{diff_pct:+.2f}% vs. Baseline" if selected_col != "baseline" else "Reference Scenario"
            )
        with k2:
            st.metric(
                f"Baseline 95% CI ({final_year}, TWh)",
                f"{final_row['lower_95']:,.0f} – {final_row['upper_95']:,.0f}"
            )
        with k3:
            st.metric("Forecast Horizon", f"{int(df_proj['year'].min())}–{final_year} ({len(df_proj)} years)")

        # Build Interactive Plotly Chart
        fig = go.Figure()

        # Historical World series (from 1985 onward) — neutral slate color visible in light & dark mode
        if df_energy is not None:
            hist = df_energy[(df_energy["country"] == "World") & (df_energy["year"] >= 1985)].sort_values("year")
            fig.add_trace(go.Scatter(
                x=hist["year"], y=hist["primary_energy_consumption"],
                mode="lines", name="Historical (1985–2020)",
                line=dict(color="#64748B", width=2.5)
            ))

        # Shaded 95% Confidence Range
        fig.add_trace(go.Scatter(
            x=df_proj["year"].tolist() + df_proj["year"].tolist()[::-1],
            y=df_proj["upper_95"].tolist() + df_proj["lower_95"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(59, 130, 246, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="95% Confidence Range"
        ))

        # Selected Scenario Line (highlighted)
        color_map = {
            "baseline": "#3B82F6",
            "gdp_faster": "#EF4444",
            "gdp_slower": "#22C55E"
        }
        fig.add_trace(go.Scatter(
            x=df_proj["year"], y=df_proj[selected_col],
            mode="lines+markers",
            name=selected_label,
            line=dict(color=color_map[selected_col], width=3)
        ))

        # Always show Baseline dashed if comparing a what-if scenario
        if selected_col != "baseline":
            fig.add_trace(go.Scatter(
                x=df_proj["year"], y=df_proj["baseline"],
                mode="lines+markers",
                name="Baseline Forecast",
                line=dict(color="#3B82F6", width=2, dash="dash")
            ))

        fig.update_layout(
            title=f"Global Primary Energy Projection — {selected_label} (2021–{final_year})",
            xaxis_title="Year",
            yaxis_title="Primary Energy Consumption (TWh)",
            hovermode="x unified",
            height=480,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Data Table + Download
        with st.expander(f"View & Download Full Projection Table ({int(df_proj['year'].min())}–{final_year})"):
            st.dataframe(df_proj, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Projection Results (CSV)",
                data=df_proj.to_csv(index=False).encode("utf-8"),
                file_name="projection_results.csv",
                mime="text/csv"
            )

        # Validation Errors Table
        st.subheader("Projection Validation Errors (Method Comparison)")
        if df_errors is not None:
            st.dataframe(df_errors, use_container_width=True, hide_index=True)
            st.caption("ARIMA and the Drift benchmark achieved the lowest validation error (MAPE: 1.38%), outperforming Holt's method (3.73%).")
        else:
            st.warning("`projection_validation_errors.csv` not found.")
