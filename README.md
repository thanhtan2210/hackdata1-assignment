# HackData 1 — Water Quality Analysis and Forecasting with PySpark

Course project for **Big Data (CO3138)**, Ho Chi Minh City University of Technology (HCMUT – VNU-HCM).
Group 14 · Phan Thanh Tấn (2213076) · Advisor: Đinh Phúc Hưng.

The project builds a PySpark ETL pipeline over surface-water monitoring data from 149 stations in China (2007–2018). It computes a **Water Quality Index (WQI)** using the VN_WQI structure (Vietnamese Decision 1460/QĐ-TCMT), forecasts next-week **pH, COD (CODMn) and WQI** with machine-learning and deep-learning models, and presents the results in a Dash dashboard.

## Dashboard demo

[![Dashboard demo — click to open the full video](demo/dashboard_demo.gif)](demo/dashboard_demo.mp4)

*The preview runs at 3× speed. Click it, or open [`demo/dashboard_demo.mp4`](demo/dashboard_demo.mp4), for the full 1 min 23 s recording.*

The video walks through all five tabs:

| Tab | What it shows |
| --- | --- |
| Overview | KPIs, station map coloured by WQI class, pollution drivers, WQI trend and class mix by year |
| Station detail | Time series of the four indicators, seasonality and class distribution for one station |
| Compare | Station ranking, WQI trend per station and a year × month heatmap |
| Forecast models | Test RMSE of every model, Actual vs. Predicted for a station, results table and overall fit |
| Spark & validation | Spark configuration benchmark, sliding-window study and time-based cross-validation |

It ends by switching to the dark theme. To record the video again, start the dashboard, then run `pip install playwright imageio-ffmpeg`, `playwright install ffmpeg` and `python demo/record_demo.py` (the script drives the installed Microsoft Edge).

## Key results (test set, from 2016-05-01)

| Target | Best model | RMSE | R² | vs. Persistence |
| --- | --- | --- | --- | --- |
| pH | GRU | 0.182 | 0.894 | −11.3 % RMSE |
| CODMn | XGBoost | 0.850 | 0.862 | on par |
| WQI | GRU | 5.591 | 0.876 | −9.0 % RMSE |

- WQI classes derived from GRU forecasts are correct for **82.4 %** of test weeks.
- LSTM / GRU / BiLSTM use a **4-week** sliding window, chosen by validation RMSE among {4, 8, 12, 24, 52}.
- Tuning the Spark configuration (partitions, caching, shuffle partitions) made the pipeline up to **2.5×** faster than the default settings.

## Repository layout

```text
HackData1_WaterQuality.ipynb      Main notebook: ETL → WQI → EDA → models → validation (saves output/results.pkl)
HackData1_Spark_Benchmark.ipynb   Spark configuration benchmark (standalone)
HackData1_Summary.ipynb           Summary; reads results.pkl and spark_benchmark.csv
build_notebook.py                 Generates the three notebooks (won't overwrite executed ones unless --force)
retrain_rnn.py                    Retrains LSTM/GRU/BiLSTM with another window size (default: 4 weeks)
run_notebook.py                   Executes a notebook with nbclient
make_report.py                    Generates report figures into prototype/images/
dashboard/                        5-tab Dash dashboard (light and dark themes)
demo/                             Dashboard demo video and the Playwright script that records it
prototype/main.tex                LaTeX report (HCMUT template) → main.pdf
output/                           Results: results.pkl, model_results.csv, spark_benchmark.csv, ...
china_data_all/                   Raw data (not tracked in git)
```

## Setup

Requires Python 3.11 and Java 11 (for PySpark).

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install pyspark==3.5.* tensorflow xgboost scikit-learn pandas pyarrow matplotlib plotly dash nbformat nbclient
```

Data: put the CSV files (e.g. `weekly_land.csv`) in `china_data_all/`. On Google Colab the notebook mounts Google Drive and reads the data from there.

## How to run

1. **Main notebook** — open `HackData1_WaterQuality.ipynb` in Colab or VS Code and run all cells. The last cell saves `output/results.pkl`.
2. **Spark benchmark** — `python run_notebook.py HackData1_Spark_Benchmark.ipynb`.
3. **Summary** — run `HackData1_Summary.ipynb`.
4. **Retrain the recurrent models** (optional) — `python retrain_rnn.py --win 4`. This updates `output/results.pkl` and keeps the previous version as `output/results_win12.pkl`.
5. **Dashboard** — `python dashboard/app.py`, then open <http://localhost:8060>. URL parameters: `?tab=overview|site|compare|model|spark`, `?theme=dark`.
6. **Report** — run `python make_report.py` to build the figures, then run `pdflatex main.tex` twice inside `prototype/`.

> **Note for Windows:** without `winutils` / `HADOOP_HOME`, Spark cannot write files. The notebook falls back to writing Parquet with pyarrow, and the benchmark skips the Parquet-read configurations.

## Method overview

- **ETL (PySpark):** parse dates from several formats; remove outliers using physical bounds, then IQR (k = 3) per station × indicator; build a regular weekly grid and forward-fill gaps of up to 4 weeks.
- **WQI:** `WQI = q_pH/100 × mean(q_DO, q_CODMn, q_NH4)`, grouped into 6 classes from Excellent (≥ 91) to Severely polluted (< 10).
- **Models:** Persistence (baseline), Random Forest and GBT (Spark MLlib, grid search on validation), XGBoost (early stopping), and multi-output LSTM/GRU/BiLSTM. The 69 features include lags, rolling statistics, seasonality and station coordinates.
- **Validation:** time-based split (train < 2015-03-22 ≤ validation < 2016-05-01 ≤ test), expanding-window cross-validation, and Actual vs. Predicted plots.

## License

Released under the [MIT License](LICENSE).
