# Energy Demand and Solar Generation Forecasting (Italy 2016)

Comparative time-series forecasting study of hourly national electricity load (`IT_load_new`) and photovoltaic solar generation (`IT_solar_generation`) in Italy across the 2016 leap year using classical **ARIMA(2,0,2)** and a tuned **LSTM** neural network.

- **Course:** CSET 369 — Time Series Analysis (Phase 3 Final Evaluation)
- **Institution:** Bennett University, Greater Noida, Uttar Pradesh, India
- **Author:** Ishank Pandey (`S24CSEU0694`)
- **Faculty Supervisor:** Dr. Uphar Singh

---

## Project Overview

Balancing electricity supply and demand in real time requires anticipating both consumer load patterns and weather-driven solar output. This project builds an end-to-end forecasting pipeline comparing:
- **Phase 2 Baseline:** Non-seasonal **ARIMA(2,0,2)** selected via Augmented Dickey-Fuller (ADF) stationarity testing and ACF/PACF diagnostics.
- **Phase 3 Deep Learning:** A stacked **LSTM** model trained on a 24-hour sliding lookback window with leakage-free scaling, dropout regularization, and early stopping.

---

## Dataset

- **Source File:** `TimeSeries_TotalSolarGen_and_Load_IT_2016.csv`
- **Upstream Source:** [Open Power System Data (OPSD) — Time Series Data Package](https://data.open-power-system-data.org/time_series/) (Version `2020-10-06`)
- **Coverage:** Full 2016 leap year (366 days × 24 hours = **8,784 hourly records**), indexed by `utc_timestamp`
- **Target Variables (MW):**
  - `IT_load_new`: Hourly national electricity demand (72 missing values detected and imputed via forward fill `ffill`; 0 missing after cleaning)
  - `IT_solar_generation`: Hourly solar photovoltaic generation (0 missing values; exhibits strict 24-hour diurnal cycles, zero nighttime output, and a ~16,000 MW spike in late October/early November 2016)
- **Train / Test Split:** Chronological **80% / 20%** split (**7,027 training hours** / **1,757 test hours**) with no shuffling or data leakage

---

## Methodology & Pipeline

1. **Data Ingestion & Preprocessing:** Parse `utc_timestamp` to datetime, audit missing entries, and apply forward-fill (`ffill`) imputation on `IT_load_new`.
2. **Exploratory Data Analysis & Stationarity:** Inspect diurnal/weekly cycles and test stationarity via ADF ($\alpha = 0.05$):
   - `IT_load_new`: ADF statistic = `-11.9739`, $p = 3.84 \times 10^{-22}$ ($d = 0$)
   - `IT_solar_generation`: ADF statistic = `-5.7413`, $p = 6.27 \times 10^{-7}$ ($d = 0$)
3. **Classical Baseline — ARIMA(2,0,2):** Chosen from ACF/PACF lag behavior and ADF stationarity ($d = 0$, outperforming $d = 1, 2$ which yielded `7,993.85` MW load RMSE).
4. **Deep Learning — Tuned LSTM:**
   - `MinMaxScaler` fitted strictly on the 80% training split; 24-hour sliding input window ($X_t = [y_{t-24}, \dots, y_{t-1}] \rightarrow y_t$).
   - Stacked architecture: `LSTM(U, return_sequences=True)` $\rightarrow$ `Dropout(0.2)` $\rightarrow$ `LSTM(U/2)` $\rightarrow$ `Dense(1)` with `U` $\in \{32, 64\}$, 10% validation split, Adam optimizer, MSE loss, batch size 64, up to 15 epochs, and `EarlyStopping(patience=3, restore_best_weights=True)`.
   - Solar predictions clipped at $\ge 0$ MW after inverse scaling.
5. **Evaluation Metrics:** **RMSE** (MW), **MAE** (MW), and **Safe MAPE** (%) (masked to daylight hours where actual solar generation $> 0.001$ MW to avoid division by zero), alongside 7-day zoomed forecast plots (October 20–27, 2016).

---

## Key Results Summary

- **ARIMA(2,0,2) Baseline RMSE:** `7,714.95` MW for `IT_load_new` and `2,486.15` MW for `IT_solar_generation`. Over the 1,757-hour test horizon, static multi-step ARIMA forecasts revert to flat horizontal means (~`32,200` MW for load; ~`2,240` MW for solar) and miss diurnal oscillations.
- **Tuned LSTM Performance:** Tracks morning load ramp-ups, afternoon plateaus, overnight troughs, weekend load drops (Oct 22–23), and daytime solar curves while dropping near zero at night. *(Insert final LSTM RMSE, MAE, and Safe MAPE values from your Colab run into the results table.)*

---

## Repository Contents

- `TimeSeries_TotalSolarGen_and_Load_IT_2016.csv` — 2016 hourly Italy load and solar dataset
- `Time_Series_Project.ipynb` (and exported notebook PDF) — End-to-end preprocessing, ARIMA(2,0,2), and LSTM training/evaluation code
- `Energy_Demand_Forecasting_IEEE_Report.docx` — IEEE-formatted project report
- `Energy_Demand_Forecasting_Presentation.pptx` — 10-slide Phase 3 evaluation presentation
- `README.md` — Project documentation