# Global Energy Consumption Prediction

This project cleans global energy data (1985–2020) and forecasts primary energy consumption up to 2026 using the [World Energy Consumption](https://www.kaggle.com/datasets/pralabhpoudel/world-energy-consumption) dataset from Kaggle.

**Repo link:** `https://github.com/<your-username>/<your-repo-name>`

## Files

* **`Datamining.ipynb`** — Downloads the raw data, removes aggregate rows, fills in missing GDP values, creates lagged features, and saves the cleaned dataset as `energy_clean.csv`.
* **`World_Energy_Projection.ipynb`** — Uses `energy_clean.csv` to plot historical trends, test forecasting models (ARIMA, Holt, and a simple drift baseline), predict 2021–2026 energy use, and run ±2% GDP growth scenarios.
* **Outputs:**
  * `energy_clean.csv` — Cleaned dataset ready for modeling.
  * `world_energy_history.png` — Historical trend chart (1985–2020).
  * `world_energy_projection_scenarios.png` — Forecast and GDP scenario chart (2021–2026).

## How to Run

### Using Google Colab

1. Open `Datamining.ipynb` in Colab and run all cells. It will download the raw dataset and save `energy_clean.csv` to your computer.
2. Open `World_Energy_Projection.ipynb` in Colab, upload `energy_clean.csv`, and run all cells to get the tables and charts.

### Running Locally

1. Clone this repo:

   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Install the required packages:

   ```bash
   pip install pandas numpy scikit-learn joblib kagglehub statsmodels matplotlib jupyter
   ```
3. Open and run `Datamining.ipynb` first, then `World_Energy_Projection.ipynb`.\
   *(If you run locally, comment out the `google.colab` download cell at the end of `Datamining.ipynb` and update the output path from `/content/` to a local folder.)*

## Quick Results

* **Best model (6-year backtest):** `ARIMA(0,1,0)` and the drift benchmark tied with **1.38% MAPE** (MAE: 1,988.89 TWh). Holt's method had 3.73% MAPE.
* **2026 Baseline Forecast:** **169,880.86 TWh** (95% CI: 159,821.19 – 179,940.54 TWh).

## Note

There are no API keys, passwords, or Kaggle tokens in this repo.
