import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# ---------------------------------------------------------
# Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Global Energy Consumption Dashboard",
    page_icon="⚡",
    layout="wide"
)

st.title("Global Primary Energy Consumption Dashboard")
st.caption("Prepared for the International Energy Agency (IEA) & National Energy Planning Authorities")

# ---------------------------------------------------------
# Data Loading
# ---------------------------------------------------------
@st.cache_data
def load_csv(filename):
    if os.path.exists(filename):
        return pd.read_csv(filename)
    return None

df_energy = load_csv("energy_clean.csv")
df_proj = load_csv("projection_results.csv")
df_errors = load_csv("projection_validation_errors.csv")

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

        col1, col2, col3 = st.columns(3)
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
                    st.metric(f"Global Consumption ({latest_yr})", f"{w_val:,.2f} TWh", f"{pct:+.2f}% YoY")
                else:
                    st.metric(f"Global Consumption ({latest_yr})", f"{w_val:,.2f} TWh")
            else:
                total_energy = latest_df["primary_energy_consumption"].sum()
                st.metric(f"Selected Total ({latest_yr})", f"{total_energy:,.2f} TWh")

        # Trend Line Chart
        fig_line = px.line(
            filtered,
            x="year",
            y="primary_energy_consumption",
            color="country",
            title=f"Primary Energy Consumption ({year_range[0]}–{year_range[1]})",
            labels={"primary_energy_consumption": "Primary Energy Consumption (TWh)", "year": "Year", "country": "Country / Region"}
        )
        fig_line.update_layout(hovermode="x unified")
        st.plotly_chart(fig_line, use_container_width=True)

        # GDP vs Energy Scatter Plot (exclude 'World' aggregate so countries are visible)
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
                title=f"GDP vs. Primary Energy Consumption — Countries Only ({latest_yr})",
                labels={"gdp": "GDP (USD, log scale)", "primary_energy_consumption": "Primary Energy Consumption (TWh)", "country": "Country"}
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with st.expander("Preview Filtered Data"):
            st.dataframe(filtered.head(50), use_container_width=True)

# =========================================================
# VIEW 2: PREDICTION (Placeholder until model is pushed)
# =========================================================
elif view == "Prediction":
    st.header("Country Energy Consumption Prediction")
    st.info(
        "Waiting for the Prediction Modeller to push the trained model file "
        "(e.g., `final_model.pkl` / `.joblib`) and feature importance outputs. "
        "Run `git pull` once they commit it, then wire up the inputs below."
    )

    st.subheader("Simulate Country Inputs")
    c1, c2 = st.columns(2)
    with c1:
        prev_energy = st.number_input("Previous Year Primary Energy Consumption (TWh)", min_value=0.0, value=100.0)
        population = st.number_input("Population", min_value=0, value=34000000)
    with c2:
        gdp = st.number_input("GDP (USD)", min_value=0.0, value=400000000000.0)
        other_ind = st.number_input("Additional Economic Indicator", value=0.0)

    if st.button("Predict Annual Consumption", type="primary"):
        st.warning("Model file not yet connected. Once `final_model.pkl` is added, this button will run `model.predict()`.")

    st.divider()
    st.subheader("Model Explanation (Feature Importance / SHAP)")
    st.caption("Feature importance or SHAP bar chart will be displayed here once exported from the notebook.")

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

        # Key KPI comparison for 2026
        final_row = df_proj.iloc[-1]
        final_year = int(final_row["year"])
        baseline_final = float(final_row["baseline"])
        scenario_final = float(final_row[selected_col])
        diff_pct = ((scenario_final - baseline_final) / baseline_final) * 100

        k1, k2, k3 = st.columns(3)
        with k1:
            st.metric(f"Projected {final_year} ({selected_label})", f"{scenario_final:,.2f} TWh", f"{diff_pct:+.2f}% vs. Baseline")
        with k2:
            st.metric(f"95% Confidence Range ({final_year})", f"{final_row['lower_95']:,.0f} – {final_row['upper_95']:,.0f} TWh")
        with k3:
            st.metric("Forecast Horizon", f"{int(df_proj['year'].min())}–{final_year} ({len(df_proj)} years)")

        # Build Interactive Plotly Chart
        fig = go.Figure()

        # Historical World series (from 1985 onward)
        if df_energy is not None:
            hist = df_energy[(df_energy["country"] == "World") & (df_energy["year"] >= 1985)].sort_values("year")
            fig.add_trace(go.Scatter(
                x=hist["year"], y=hist["primary_energy_consumption"],
                mode="lines", name="Historical (1985–2020)",
                line=dict(color="#E2E8F0", width=2.5)
            ))

        # Shaded 95% Confidence Range
        fig.add_trace(go.Scatter(
            x=df_proj["year"].tolist() + df_proj["year"].tolist()[::-1],
            y=df_proj["upper_95"].tolist() + df_proj["lower_95"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(59, 130, 246, 0.2)",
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
            title=f"Global Primary Energy Projection — {selected_label} (2021–2026)",
            xaxis_title="Year",
            yaxis_title="Primary Energy Consumption (TWh)",
            hovermode="x unified",
            height=480
        )
        st.plotly_chart(fig, use_container_width=True)

        # Data Table
        with st.expander("View Full Projection Table (2021–2026)"):
            st.dataframe(df_proj, use_container_width=True)

        # Validation Errors Table
        st.subheader("Projection Validation Errors (Method Comparison)")
        if df_errors is not None:
            st.dataframe(df_errors, use_container_width=True)
            st.caption("ARIMA and the Drift benchmark achieved the lowest validation error (MAPE: 1.38%), outperforming Holt's method (3.73%).")
        else:
            st.warning("`projection_validation_errors.csv` not found.")
