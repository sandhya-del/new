# Forecast Lab 🧪
Unified **EDA → Feature Engineering → Challenger Models → Champion Selection → Forecasting** app built with **Streamlit**.

## What it does
- Upload historical data (CSV/XLSX/JSON), choose **datetime** and **target** columns, and set frequency (Daily/Monthly/Quarterly/Yearly).
- Run rich EDA: `describe()`, nulls, correlation heatmap, STL decomposition, distributions, boxplots, ACF/PACF, lag plots, target–feature regplots.
- Feature Engineering: add **target/exogenous lags** and **rolling mean/std**.
- Feature selection: **RandomForest + GridSearchCV** → Top‑K features.
- Challenger models (TimeSeriesSplit CV):
  - Linear, Polynomial, Lasso, Ridge, Bayesian Ridge, SVR, RandomForest
  - **LightGBM, XGBoost, Prophet** (optional libs)
- Metrics: **MAPE** (primary), MAE, R². **Champion** = lowest MAPE (tie → highest R²).
- Forecast forward (1–7 years or arbitrary periods) using champion model.
- Optional **SARIMA** tab (univariate) for quick projections.
- Downloads: **EDA ZIP** (plots + describe), **PDF EDA Report**, **Actuals+Forecast CSV**.
- Bonus: **FastAPI + React scaffold** download button to productionize.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Data format
- Include a **datetime column** and a **target column**.
- App resamples to your selected frequency (`D` / `MS` / `QS` / `YS`), using mean aggregation.
- Aim for **≥ 60 periods** after cleaning (lags/rolling may trim rows).

## Feature engineering
- **Target lags**: `y(t-k)` for k in a user‑specified set (e.g., 1,2,3,6,12).
- **Exogenous lags**: apply lags to input features (optional).
- **Rolling stats**: mean/std over windows (e.g., 3,6,12).

## Modeling & selection
- **Top‑K features** chosen via tuned RandomForest feature importance.
- Each challenger is tuned (GridSearchCV, TimeSeriesSplit) and evaluated on the final **time holdout**.
- **Champion** selected by lowest **MAPE** (tie‑break: higher **R²**).

## Forecasting
- For ML challengers (non‑Prophet), upload **future exogenous X** aligned to the same frequency.
- For univariate projections without future X, use **Prophet** or **SARIMA** tabs.

## Optional libraries
This project ships with optional extras to unlock more models and outputs:
- `prophet` → Prophet challenger (univariate)
- `lightgbm`, `xgboost` → gradient‑boosted trees
- `reportlab` → one‑click **PDF EDA Report**
All are included in `requirements.txt`; if you prefer a slimmer install, remove lines you don’t need.

## FastAPI + React scaffold
- At the bottom of the app, click **“Download FastAPI + React scaffold (ZIP)”**.
- Backend endpoints: `/api/eda`, `/api/train`, `/api/forecast`.
- Start backend locally:
  ```bash
  cd backend
  pip install -r requirements.txt
  uvicorn main:app --reload --host 0.0.0.0 --port 8000
  ```
- Start frontend (Vite):
  ```bash
  cd frontend
  npm install
  npm run dev
  # set VITE_BACKEND=http://localhost:8000 if needed
  ```

## Tips
- If you see **memory/cpu** constraints with heavy grids, reduce `n_splits`, test size, or grids.
- For Excel uploads, `openpyxl` is already in requirements.
- If Prophet fails to build on Windows, ensure a working C++ toolchain, or temporarily disable the Prophet challenger.

## License
MIT (use at your own risk). Pull requests welcome.
