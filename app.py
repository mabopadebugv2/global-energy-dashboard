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
# Data Loading (Cached for speed)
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
# Helper to find matching column names safely
# ---------------------------------------------------------
def find_col(df, candidates):
    if df is None:
        return None
    for col in df.columns:
        if col.lower() in [c.lower() for c in candidates]:
            return col
    return None

# ---------------------------------------------------------
# Sidebar Navigation & Filters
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
        country_col = find_col(df_energy, ["country", "entity", "nation"])
        year_col = find_col(df_energy, ["year", "date", "period"])
        energy_col = find_col(df_energy, [
            "primary_energy_consumption", "energy_consumption",
            "energy", "primary_energy", "consumption"
        ])
        gdp_col = find_col(df_energy, ["gdp", "gdp_per_capita"])

        # Fallback check if column names are different
        if not (country_col and year_col and energy_col):
            st.warning("Could not auto-detect all columns in `energy_clean.csv`. Here are the columns found:")
            st.write(list(df_energy.columns))
            st.dataframe(df_energy.head(10), use_container_width=True)
        else:
            # Working Filters in Sidebar
            st.sidebar.subheader("Overview Filters")
            all_countries = sorted(df_energy[country_col].dropna().unique().tolist())
            default_countries = [c for c in ["World", "United States", "China", "Malaysia"] if c in all_countries]
            if not default_countries:
                default_countries = all_countries[:3]

            selected_countries = st.sidebar.multiselect(
                "Select Countries / Regions",
                options=all_countries,
                default=default_countries
            )

            min_year = int(df_energy[year_col].min())
            max_year = int(df_energy[year_col].max())
            year_range = st.sidebar.slider(
                "Select Year Range",
                min_value=min_year,
                max_value=max_year,
                value=(max(min_year, max_year - 20), max_year)
            )

            filtered = df_energy[
                (df_energy[country_col].isin(selected_countries)) &
                (df_energy[year_col].between(year_range[0], year_range[1]))
            ]

            # KPI Metrics
            col1, col2, col3 = st.columns(3)
            latest_yr = filtered[year_col].max() if not filtered.empty else max_year
            latest_df = filtered[filtered[year_col] == latest_yr]

            with col1:
                st.metric("Selected Countries", len(selected_countries))
            with col2:
                st.metric("Latest Year in View", latest_yr)
            with col3:
                total_energy = latest_df[energy_col].sum() if not latest_df.empty else 0
                st.metric(f"Total Energy ({latest_yr})", f"{total_energy:,.2f}")

            # Trend Line Chart
            fig_line = px.line(
                filtered,
                x=year_col,
                y=energy_col,
                color=country_col,
                title=f"Primary Energy Consumption ({year_range[0]}–{year_range[1]})",
                labels={energy_col: "Primary Energy Consumption", year_col: "Year"}
            )
            st.plotly_chart(fig_line, use_container_width=True)

            # Optional GDP vs Energy Scatter Plot
            if gdp_col:
                fig_scatter = px.scatter(
                    latest_df,
                    x=gdp_col,
                    y=energy_col,
                    color=country_col,
                    size=energy_col,
                    hover_name=country_col,
                    title=f"GDP vs. Primary Energy Consumption ({latest_yr})"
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
        prev_energy = st.number_input("Previous Year Primary Energy Consumption", min_value=0.0, value=100.0)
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
        scenario_col = find_col(df_proj, ["scenario", "growth_scenario", "case"])
        year_col = find_col(df_proj, ["year", "date", "period"])

        # Scenario Selector
        if scenario_col:
            scenarios = df_proj[scenario_col].dropna().unique().tolist()
            selected_scenario = st.selectbox("Select Economic Growth Scenario", scenarios)
            proj_filtered = df_proj[df_proj[scenario_col] == selected_scenario]
        else:
            st.info("No `scenario` column auto-detected—showing full projection table and static chart below.")
            proj_filtered = df_proj

        # Show dynamic table
        st.subheader("Projected Values")
        st.dataframe(proj_filtered, use_container_width=True)

        # Show static scenario image as backup while customizing Plotly
        if os.path.exists("world_energy_projection_scenarios.png"):
            st.image("world_energy_projection_scenarios.png", caption="Global Energy Projection Scenarios")

        # Validation Errors Table
        st.subheader("Projection Validation Errors (Method Comparison)")
        if df_errors is not None:
            st.dataframe(df_errors, use_container_width=True)
        else:
            st.warning("`projection_validation_errors.csv` not found.")
