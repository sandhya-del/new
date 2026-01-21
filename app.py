# app.py — Forecast Lab (adds domain picker, final X-SARIMA 12–120m, scenario radio)
# Flow: Upload → EDA → Base Modeling (raw X) → Pick Active Model → (Optional) Domain picks → Re-model
#       → Forecast (Active model) with final X-SARIMA (Low/Mid/High) for dependent Y
#       → Y-SARIMA tab with UL/Mid/LL CSV → EDA bundle download

from __future__ import annotations

import io, os, re, zipfile, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Lasso, Ridge, BayesianRidge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pandas.plotting import lag_plot

# Optional libs
try:
    from prophet import Prophet
    HAVE_PROPHET = True
except Exception:
    HAVE_PROPHET = False

try:
    from lightgbm import LGBMRegressor
    HAVE_LGBM = True
except Exception:
    HAVE_LGBM = False

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False

# Optional EDA tools (playground/report)
try:
    import streamlit.components.v1 as components
    HAVE_COMPONENTS = True
except Exception:
    HAVE_COMPONENTS = False

try:
    from ydata_profiling import ProfileReport
    HAVE_YDATA = True
except Exception:
    HAVE_YDATA = False

try:
    import sweetviz as sv
    HAVE_SWEETVIZ = True
except Exception:
    HAVE_SWEETVIZ = False

try:
    import dtale
    HAVE_DTALE = True
except Exception:
    HAVE_DTALE = False


# -------------------------------------------------------------
# Utilities
# -------------------------------------------------------------
st.set_page_config(page_title="Forecast Lab", page_icon="🧪", layout="wide")

FREQ_ALIASES = {"Daily": "D", "Monthly": "MS", "Quarterly": "QS", "Yearly": "YS"}

def mape(y_true, y_pred, eps: float = 1e-8) -> float:
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

def fmt(x, d=3):
    try: return f"{x:.{d}f}"
    except Exception: return str(x)

def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    return buf

def read_any(_file):
    if _file is None: return None
    name = _file.name.lower()
    if name.endswith(".csv"):  return pd.read_csv(_file)
    if name.endswith(".json"): return pd.read_json(_file)
    if name.endswith(".xlsx") or name.endswith(".xls"): return pd.read_excel(_file)
    return None

# -------------------------------------------------------------
# Helper to ensure future_index always exists
# -------------------------------------------------------------
def ensure_future_index(eda_df, horizon_periods, freq):
    """Guarantee we have a future_index (used by SARIMA and corrected forecast parsers)."""
    if eda_df is None or len(eda_df.index) == 0:
        # fallback to today's date if no data yet
        import datetime
        last_idx = pd.Timestamp(datetime.date.today())
    else:
        last_idx = eda_df.index[-1]
    return pd.date_range(start=last_idx, periods=int(horizon_periods) + 1, freq=freq)[1:]


def base_var(name: str) -> str:
    # strip engineered suffixes to find base exogenous variable
    name = re.sub(r"_lag\d+$", "", name)
    name = re.sub(r"_roll\d+_(mean|std)$", "", name)
    name = re.sub(r"_(sq|cube|sqrt|log1p|exp)$", "", name)
    return name


# -------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------
st.sidebar.title("🧪 Forecast Lab")
st.sidebar.markdown("Model on raw X → choose active model → optional domain picks → forecast")

with st.sidebar.expander("1) Upload", expanded=True):
    file = st.file_uploader("CSV / Excel / JSON", type=["csv","xlsx","xls","json"])
    date_col = st.text_input("Datetime column (required)")
    y_col    = st.text_input("Target / dependent column (required)")
    freq_label = st.selectbox("Data frequency", list(FREQ_ALIASES.keys()), index=1)
    freq = FREQ_ALIASES[freq_label]

with st.sidebar.expander("2) Cleaning", expanded=False):
    fill_strategy = st.selectbox("Numeric NA handling", ["mean","median","constant","drop rows"], index=0)
    fill_constant = st.number_input("If constant: value", value=0.0)
    min_periods_required = st.number_input("Minimum rows after cleaning", value=60)

with st.sidebar.expander("3) Base Modeling Controls", expanded=False):
    n_splits = st.slider("TimeSeriesSplit folds", 3, 10, 5)
    test_size = st.number_input("Test size (last N rows)", min_value=12, value=12)
    top_k_features = st.slider("Top features (RF)", 3, 50, 12)
    poly_max_deg = st.slider("Max Polynomial degree", 2, 5, 3)

with st.sidebar.expander("4) Forecast Controls", expanded=False):
    if freq == "MS":
        horizon_periods = st.slider("Forecast horizon (months)", 12, 120, 36, step=1)
    else:
        horizon_periods = st.number_input("Forecast horizon (periods)", 1, 7*366, 36)
    river_pct = st.slider("River band % (for X/Y SARIMA CIs)", 35, 95, 80, 5)
    future_exog_file = st.file_uploader("Optional: future exogenous X", type=["csv","xlsx","xls","json"], key="futurex")
    auto_sarima_exog = st.checkbox("Auto-forecast exogenous with SARIMA (if future X missing)", value=True)

with st.sidebar.expander("5) Domain inputs (no file upload)", expanded=False):
    domain_prefix = st.text_input("Prefix for domain columns", value="dom_")

with st.sidebar.expander("6) Y-SARIMA (dependent)", expanded=False):
    enable_y_sarima_tab = st.checkbox("Show dependent SARIMA tab", value=True)
    seasonal_period_y = st.number_input("Seasonal period s (Y)", min_value=0, value=12)
    p_max_y = st.slider("p max (Y)", 0, 5, 2)
    d_max_y = st.slider("d max (Y)", 0, 2, 1)
    q_max_y = st.slider("q max (Y)", 0, 5, 2)
    P_max_y = st.slider("P max (Y)", 0, 2, 1)
    D_max_y = st.slider("D max (Y)", 0, 1, 1)
    Q_max_y = st.slider("Q max (Y)", 0, 2, 1)

with st.sidebar.expander("7) X-SARIMA (independent variables)", expanded=False):
    enable_x_sarima_tab = st.checkbox("Show X-SARIMA tab", value=True)
    seasonal_period_x = st.number_input("Seasonal period s (X)", min_value=0, value=12)


# -------------------------------------------------------------
# Load & Prepare (NO domain file merge; domain picks happen later)
# -------------------------------------------------------------
raw_df = read_any(file)
if raw_df is not None:
    st.success(f"Loaded dataset: {raw_df.shape}")

prep_df = None
if raw_df is not None and date_col and y_col:
    try:
        df = raw_df.copy()
        if date_col not in df.columns: raise ValueError(f"Missing datetime column: {date_col}")
        if y_col not in df.columns:    raise ValueError(f"Missing target column: {y_col}")
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col).set_index(date_col)
        prep_df = df.resample(freq).mean(numeric_only=True)
    except Exception as e:
        st.error(str(e))


# -------------------------------------------------------------
# EDA
# -------------------------------------------------------------
correlation_img = None; decomp_img = None; extra_imgs = []

if prep_df is not None:
    st.header("📊 EDA")

    st.subheader("1) describe()")
    st.dataframe(prep_df.describe().T)

    st.subheader("2) Missing values")
    st.write(prep_df.isna().sum().sort_values(ascending=False).to_frame("null_count"))

    # Impute for plotting & base modeling
    eda_df = prep_df.copy()
    if fill_strategy == "drop rows":
        eda_df = eda_df.dropna()
    else:
        num_cols = eda_df.select_dtypes(include=[np.number]).columns.tolist()
        strategy = fill_strategy if fill_strategy in ["mean","median"] else "constant"
        val = None if strategy != "constant" else fill_constant
        eda_df[num_cols] = SimpleImputer(strategy=strategy, fill_value=val).fit_transform(eda_df[num_cols])

    # ---- Apply persisted domain picks (added after model selection) ----
    persisted_dom = st.session_state.get("__dom_base_cols", [])
    if persisted_dom:
        added_now = []
        for c in persisted_dom:
            dom_name = f"{domain_prefix}{c}" if domain_prefix else f"dom_{c}"
            if c in eda_df.columns and dom_name not in eda_df.columns:
                eda_df[dom_name] = eda_df[c]
                added_now.append(dom_name)
        if added_now:
            st.info(f"Persisted domain columns present: {added_now}")

    st.subheader("3) Correlation matrix")
    corr = eda_df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9,6)); sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax); st.pyplot(fig)
    correlation_img = fig_to_bytes(fig)

    st.subheader("4) Target over time")
    fig_ts = go.Figure(); fig_ts.add_trace(go.Scatter(x=eda_df.index, y=eda_df[y_col], mode='lines', name=y_col))
    fig_ts.update_layout(title=f"{y_col} over time", xaxis_title="Date", yaxis_title=y_col); st.plotly_chart(fig_ts, use_container_width=True)

    st.subheader("5) STL decomposition")
    try:
        period_guess = {"D":7,"MS":12,"QS":4,"YS":1}.get(freq,12)
        res = seasonal_decompose(eda_df[y_col].dropna(), model='additive', period=period_guess, extrapolate_trend='freq')
        fig_dec, axes = plt.subplots(4,1, figsize=(10,8), sharex=True)
        axes[0].plot(res.observed);  axes[0].set_title('Observed')
        axes[1].plot(res.trend);     axes[1].set_title('Trend')
        axes[2].plot(res.seasonal);  axes[2].set_title('Seasonality')
        axes[3].plot(res.resid);     axes[3].set_title('Residual')
        st.pyplot(fig_dec); decomp_img = fig_to_bytes(fig_dec)
    except Exception as e:
        st.warning(f"Decompose skipped: {e}")

    st.subheader("6) Distributions & Outliers")
    num_cols = [c for c in eda_df.columns if c != y_col]
    cols = [y_col] + num_cols[:min(8,len(num_cols))]
    try:
        eda_df[cols].hist(bins=30, figsize=(12,6)); plt.tight_layout(); st.pyplot(plt.gcf()); extra_imgs.append(fig_to_bytes(plt.gcf()))
    except Exception:
        pass
    if len(num_cols):
        fig_box, ax = plt.subplots(figsize=(10,4)); sns.boxplot(data=eda_df[[y_col] + num_cols[:min(5,len(num_cols))]], ax=ax)
        ax.set_title("Boxplots"); st.pyplot(fig_box); extra_imgs.append(fig_to_bytes(fig_box))

    st.subheader("7) ACF / PACF / Lag plot (target)")
    try:
        fig_acf, ax = plt.subplots(figsize=(8,3)); plot_acf(eda_df[y_col].dropna(), ax=ax, lags=36); st.pyplot(fig_acf); extra_imgs.append(fig_to_bytes(fig_acf))
        fig_pacf, ax = plt.subplots(figsize=(8,3)); plot_pacf(eda_df[y_col].dropna(), ax=ax, lags=36, method='ywm'); st.pyplot(fig_pacf); extra_imgs.append(fig_to_bytes(fig_pacf))
        fig_lag, ax = plt.subplots(figsize=(4,4)); lag_plot(eda_df[y_col], ax=ax); ax.set_title("Lag plot"); st.pyplot(fig_lag); extra_imgs.append(fig_to_bytes(fig_lag))
    except Exception as e:
        st.warning(f"ACF/PACF skipped: {e}")

    # ---------- EDA Playground ----------
    st.header("🔎 EDA Playground")
    work_df = eda_df.copy()
    numeric_cols = work_df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = work_df.columns.tolist()

    with st.expander("Make your own chart", expanded=False):
        chart_type = st.selectbox("Chart type",
            ["line","area","bar","scatter","histogram","box","violin","density heatmap","scatter matrix","correlation heatmap"], 0)
        x_col = st.selectbox("X axis", ["(index)"] + all_cols, index=0)
        y_cols = st.multiselect("Y / Value", numeric_cols, default=[y_col] if y_col in numeric_cols else numeric_cols[:1])
        color_col = st.selectbox("Color (optional)", ["(none)"] + all_cols, index=0)
        facet_col = st.selectbox("Facet column (optional)", ["(none)"] + all_cols, index=0)
        facet_row = st.selectbox("Facet row (optional)", ["(none)"] + all_cols, index=0)
        agg_fun = st.selectbox("Aggregate (for bar/area/line)", ["none","mean","sum","min","max","median"], 0)

        with st.expander("Filters", expanded=False):
            for col in numeric_cols[:8]:
                mn, mx = float(work_df[col].min()), float(work_df[col].max())
                val = st.slider(f"{col} range", min_value=mn, max_value=mx, value=(mn, mx))
                work_df = work_df[(work_df[col] >= val[0]) & (work_df[col] <= val[1])]

        if x_col == "(index)":
            work_df = work_df.copy().reset_index().rename(columns={work_df.index.name or "index": "index_"})
            x_use = "index_"
        else:
            x_use = x_col
        color_use = None if color_col == "(none)" else color_col
        facet_col_use = None if facet_col == "(none)" else facet_col
        facet_row_use = None if facet_row == "(none)" else facet_row

        import plotly.express as px
        def maybe_aggregate(df, xs, ys):
            if agg_fun == "none" or len(ys) != 1: return df
            agg_map = {"mean":"mean","sum":"sum","min":"min","max":"max","median":"median"}
            gcols = [xs] + [c for c in [color_use, facet_col_use, facet_row_use] if c]
            return df.groupby(gcols, dropna=False)[ys[0]].agg(agg_map[agg_fun]).reset_index()

        fig = None; dfp = work_df.reset_index(drop=False)
        try:
            if chart_type in ["line","area","bar"]:
                dfp = maybe_aggregate(dfp, x_use, y_cols)
                if chart_type == "line":
                    fig = px.line(dfp, x=x_use, y=y_cols, color=color_use, facet_col=facet_col_use, facet_row=facet_row_use)
                elif chart_type == "area":
                    fig = px.area(dfp, x=x_use, y=y_cols, color=color_use, facet_col=facet_col_use, facet_row=facet_row_use)
                else:
                    fig = px.bar(dfp, x=x_use, y=y_cols[0] if len(y_cols)==1 else y_cols, color=color_use,
                                 facet_col=facet_col_use, facet_row=facet_row_use, barmode="group")
            elif chart_type == "scatter":
                fig = px.scatter(dfp, x=x_use, y=y_cols[0] if len(y_cols) else None, color=color_use,
                                 facet_col=facet_col_use, facet_row=facet_row_use, trendline="ols")
            elif chart_type == "histogram":
                fig = px.histogram(dfp, x=y_cols[0] if len(y_cols) else x_use, color=color_use, marginal="box",
                                   facet_col=facet_col_use, facet_row=facet_row_use, nbins=50)
            elif chart_type == "box":
                fig = px.box(dfp, x=color_use, y=y_cols[0] if len(y_cols) else None, points="suspectedoutliers",
                             facet_col=facet_col_use, facet_row=facet_row_use)
            elif chart_type == "violin":
                fig = px.violin(dfp, x=color_use, y=y_cols[0] if len(y_cols) else None, box=True, points="all",
                                facet_col=facet_col_use, facet_row=facet_row_use)
            elif chart_type == "density heatmap":
                if len(numeric_cols) >= 2:
                    xh = st.selectbox("Heatmap X", numeric_cols, 0, key="hmx")
                    yh = st.selectbox("Heatmap Y", numeric_cols, 1, key="hmy")
                    fig = px.density_heatmap(dfp, x=xh, y=yh, nbinsx=40, nbinsy=40, facet_col=facet_col_use, facet_row=facet_row_use)
                else:
                    st.warning("Need at least two numeric columns.")
            elif chart_type == "scatter matrix":
                cols_sm = st.multiselect("Scatter-matrix columns", numeric_cols, default=numeric_cols[:4])
                if len(cols_sm) >= 2:
                    fig = px.scatter_matrix(dfp, dimensions=cols_sm, color=color_use)
                else:
                    st.warning("Select at least two numeric columns.")
            elif chart_type == "correlation heatmap":
                cm = dfp[numeric_cols].corr()
                import plotly.figure_factory as ff
                fig = ff.create_annotated_heatmap(z=cm.values, x=list(cm.columns), y=list(cm.index),
                                                  showscale=True, colorscale="RdBu", reversescale=True, zmid=0)
        except Exception as e:
            st.error(f"Plot failed: {e}")

        if fig is not None:
            fig.update_layout(margin=dict(l=10,r=10,t=40,b=10))
            st.plotly_chart(fig, use_container_width=True)

    # ---------- Auto EDA Reports ----------
    st.header("⚡ Auto EDA Reports")
    with st.expander("Generate profiling reports", expanded=False):
        if HAVE_YDATA and st.button("Generate ydata-profiling (HTML)"):
            try:
                pr = ProfileReport(eda_df.reset_index(drop=False), title="Profiling Report", minimal=False)
                html = pr.to_html()
                st.success("Profiling ready below.")
                if HAVE_COMPONENTS: components.html(html, height=800, scrolling=True)
                st.download_button("Download profiling_report.html", data=html, file_name="profiling_report.html", mime="text/html")
            except Exception as e:
                st.error(f"Profiling failed: {e}")
        if HAVE_SWEETVIZ and st.button("Generate Sweetviz (HTML)"):
            try:
                report = sv.analyze(eda_df.reset_index(drop=False))
                html_path = os.path.join(os.getcwd(), "sweetviz_report.html")
                report.show_html(html_path, open_browser=False)
                with open(html_path, "r", encoding="utf-8") as f: html = f.read()
                st.success("Sweetviz ready below.")
                if HAVE_COMPONENTS: components.html(html, height=800, scrolling=True)
                st.download_button("Download sweetviz_report.html", data=html, file_name="sweetviz_report.html", mime="text/html")
            except Exception as e:
                st.error(f"Sweetviz failed: {e}")
        if HAVE_DTALE:
            st.caption("D-Tale opens a grid UI in your browser.")
            if st.button("Launch D-Tale"):
                try:
                    d = dtale.show(eda_df.reset_index(drop=False), ignore_duplicate=True)
                    link = None
                    for attr in ("_main_url", "main_url"):
                        val = getattr(d, attr, None)
                        if callable(val): link = val(); break
                        if isinstance(val, str): link = val; break
                    if not link:
                        port = getattr(d, "_port", None) or getattr(d, "port", None)
                        if port: link = f"http://localhost:{port}"
                    if not link: raise RuntimeError("Could not resolve D-Tale URL.")
                    st.success("D-Tale started. Open the link below:")
                    st.markdown(f"[Open D-Tale UI]({link})")
                except Exception as e:
                    st.error(f"D-Tale failed to start: {e}")
        else:
            st.info("Install `dtale` to enable grid UI.")


# -------------------------------------------------------------
# Base Modeling (raw X only) — uses eda_df (with any dom_* added)
# -------------------------------------------------------------
champion_name = None; champion_model = None
base_top_features: list[str] = []
base_feature_cols: list[str] = []
model_df_base = None
res_df_base = None
model_store_base = {}
per_model_figs_base = {}  # store plots

if prep_df is not None:
    st.header("🤖 Base Modeling (raw X only)")
    model_df_base = eda_df.copy().dropna()
    base_feature_cols = [c for c in model_df_base.columns if c != y_col]

    if len(model_df_base) < int(min_periods_required) or len(base_feature_cols) == 0:
        st.error("Need more rows or independent variables.")
    else:
        # Split
        train_df = model_df_base.iloc[:-int(test_size)] if test_size < len(model_df_base) else model_df_base.iloc[:-1]
        test_df  = model_df_base.iloc[-int(test_size):] if test_size < len(model_df_base) else model_df_base.iloc[-1:]
        X_train, y_train = train_df[base_feature_cols], train_df[y_col]
        X_test,  y_test  = test_df[base_feature_cols],  test_df[y_col]

        st.subheader("1) RandomForest Feature Importance (raw X)")
        rf_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("rf", RandomForestRegressor(random_state=42))])
        rf_grid = {"rf__n_estimators":[200,400], "rf__max_depth":[None,6,10], "rf__min_samples_split":[2,5]}
        tscv = TimeSeriesSplit(n_splits=n_splits)
        rf_search = GridSearchCV(rf_pipe, rf_grid, cv=tscv, scoring='neg_mean_absolute_error', n_jobs=-1)
        rf_search.fit(X_train, y_train)
        best_rf = rf_search.best_estimator_
        importances = best_rf.named_steps['rf'].feature_importances_
        imp_df = pd.DataFrame({"feature": base_feature_cols, "importance": importances}).sort_values("importance", ascending=False)
        st.dataframe(imp_df)
        fig_imp = go.Figure(go.Bar(x=imp_df.head(30)['feature'], y=imp_df.head(30)['importance']))
        fig_imp.update_layout(title="Feature Importance (RF, raw X)", xaxis_title="Feature", yaxis_title="Importance")
        st.plotly_chart(fig_imp, use_container_width=True)
        base_top_features = imp_df.head(int(top_k_features))["feature"].tolist()
        st.success(f"Top-{int(top_k_features)} (raw X): {base_top_features}")

        st.subheader("2) Challenger Models (raw X; full metrics & plots)")
        challengers = {
            "LinearRegression": Pipeline([("impute", SimpleImputer()), ("lr", LinearRegression())]),
            "Polynomial": Pipeline([("impute", SimpleImputer()), ("poly", PolynomialFeatures(include_bias=False)),
                                    ("scaler", StandardScaler(with_mean=False)), ("lr", LinearRegression())]),
            "Lasso": Pipeline([("impute", SimpleImputer()), ("scaler", StandardScaler()), ("lasso", Lasso(max_iter=20000))]),
            "Ridge": Pipeline([("impute", SimpleImputer()), ("scaler", StandardScaler()), ("ridge", Ridge())]),
            "BayesianRidge": Pipeline([("impute", SimpleImputer()), ("scaler", StandardScaler()), ("bayes", BayesianRidge())]),
            "SVR": Pipeline([("impute", SimpleImputer()), ("scaler", StandardScaler()), ("svr", SVR())]),
            "RandomForest": Pipeline([("impute", SimpleImputer()), ("rf", RandomForestRegressor(random_state=42))]),
        }
        if HAVE_LGBM:
            challengers["LightGBM"] = Pipeline([("impute", SimpleImputer()), ("lgbm", LGBMRegressor(random_state=42))])
        if HAVE_XGB:
            challengers["XGBoost"] = Pipeline([("impute", SimpleImputer()), ("xgb", XGBRegressor(
                random_state=42, objective="reg:squarederror", n_estimators=500
            ))])

        grids = {
            "LinearRegression": {},
            "Polynomial": {"poly__degree": list(range(2, int(poly_max_deg)+1))},
            "Lasso": {"lasso__alpha": [1e-3, 1e-2, 1e-1, 1, 10]},
            "Ridge": {"ridge__alpha": [1e-3, 1e-2, 1e-1, 1, 10]},
            "BayesianRidge": {},
            "SVR": {"svr__C": [0.1, 1, 10, 100], "svr__epsilon": [0.01, 0.1, 0.5, 1.0], "svr__kernel": ["rbf", "linear"]},
            "RandomForest": {"rf__n_estimators": [200, 400], "rf__max_depth": [None, 6, 10], "rf__min_samples_split": [2, 5]},
            "LightGBM": {"lgbm__num_leaves": [31, 63], "lgbm__learning_rate": [0.05, 0.1], "lgbm__n_estimators": [300, 600]} if HAVE_LGBM else {},
            "XGBoost": {"xgb__max_depth": [3, 5, 7], "xgb__learning_rate": [0.03, 0.1], "xgb__subsample": [0.8, 1.0]} if HAVE_XGB else {},
        }

        Xtr, Xte = X_train[base_top_features], X_test[base_top_features]
        tscv = TimeSeriesSplit(n_splits=n_splits)
        results = []
        model_store_base = {}
        per_model_figs_base = {}
        progress = st.progress(0.0)
        names = list(challengers.keys())

        for i, name in enumerate(names, 1):
            pipe = challengers[name]
            grid = grids.get(name, {})
            search = GridSearchCV(pipe, grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
            search.fit(Xtr, y_train)
            best = search.best_estimator_
            best.fit(Xtr, y_train)

            # Train metrics
            train_pred = best.predict(Xtr)
            tr_mae = mean_absolute_error(y_train, train_pred)
            tr_mape = mape(y_train, train_pred)
            tr_r2 = r2_score(y_train, train_pred)

            # Test metrics
            test_pred = best.predict(Xte)
            te_mae = mean_absolute_error(y_test, test_pred)
            te_mape = mape(y_test, test_pred)
            te_r2 = r2_score(y_test, test_pred)

            results.append({
                "model": name,
                "Train MAE": tr_mae, "Train MAPE": tr_mape, "Train R2 (Score)": tr_r2,
                "Test MAE": te_mae, "Test MAPE": te_mape, "Test R2 (Score)": te_r2
            })
            model_store_base[name] = best

            # Plot
            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(x=y_train.index, y=y_train.values, mode='lines', name='Train Actual'))
            fig_pred.add_trace(go.Scatter(x=y_train.index, y=train_pred,    mode='lines', name=f'Train Pred ({name})'))
            fig_pred.add_trace(go.Scatter(x=y_test.index,  y=y_test.values, mode='lines', name='Test Actual'))
            fig_pred.add_trace(go.Scatter(x=y_test.index,  y=test_pred,     mode='lines', name=f'Test Pred ({name})'))
            fig_pred.update_layout(title=f"{name} – Train/Test", xaxis_title="Date", yaxis_title=y_col)
            per_model_figs_base[name] = fig_pred

            st.plotly_chart(fig_pred, use_container_width=True)
            progress.progress(i/len(names))

        # Optional Prophet challenger (univariate)
        if HAVE_PROPHET:
            try:
                pr_df = model_df_base[[y_col]].reset_index(); pr_df.columns = ["ds", "y"]
                pr_m  = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
                pr_m.fit(pr_df.iloc[:-int(test_size)])
                future = pr_df[["ds"]].iloc[-int(test_size):]
                pr_pred_test = pr_m.predict(future)["yhat"].values
                pr_fit = pr_m.predict(pr_df.iloc[:-int(test_size)][["ds"]])["yhat"].values
                y_tr_p = y_train.values[:len(pr_fit)]
                tr_mae = mean_absolute_error(y_tr_p, pr_fit)
                tr_mape = mape(y_tr_p, pr_fit)
                tr_r2 = r2_score(y_tr_p, pr_fit)
                te_mae = mean_absolute_error(y_test.values, pr_pred_test)
                te_mape = mape(y_test.values, pr_pred_test)
                te_r2 = r2_score(y_test.values, pr_pred_test)
                results.append({
                    "model": "Prophet",
                    "Train MAE": tr_mae, "Train MAPE": tr_mape, "Train R2 (Score)": tr_r2,
                    "Test MAE": te_mae, "Test MAPE": te_mape, "Test R2 (Score)": te_r2
                })
                model_store_base["Prophet"] = pr_m

                figp = go.Figure()
                figp.add_trace(go.Scatter(x=y_train.index, y=y_train.values, mode='lines', name='Train Actual'))
                figp.add_trace(go.Scatter(x=y_train.index, y=pr_fit,         mode='lines', name='Train Pred (Prophet)'))
                figp.add_trace(go.Scatter(x=y_test.index,  y=y_test.values,  mode='lines', name='Test Actual'))
                figp.add_trace(go.Scatter(x=y_test.index,  y=pr_pred_test,   mode='lines', name='Test Pred (Prophet)'))
                figp.update_layout(title="Prophet – Train/Test", xaxis_title="Date", yaxis_title=y_col)
                per_model_figs_base["Prophet"] = figp
                st.plotly_chart(figp, use_container_width=True)
            except Exception:
                pass

        # Leaderboard with full metrics
        res_df_base = pd.DataFrame(results).sort_values(["Test MAPE","Test R2 (Score)"], ascending=[True, False])
        st.subheader("3) Base Results (sorted by Test MAPE asc, Test R² desc)")
        st.dataframe(res_df_base)

        # Let the user choose ANY model as Active
        options = list(res_df_base["model"])
        default_idx = 0
        chosen_base_model_name = st.selectbox("Select ACTIVE base model", options, index=default_idx,
                                              help="Pick any model; not necessarily the #1.")
        champion_name = chosen_base_model_name
        champion_model = model_store_base[chosen_base_model_name]
        st.success(f"Active Base Model: {champion_name}")

# -------------------------------------------------------------
# Domain inputs (post model selection) — only vars NOT in Top-N
# -------------------------------------------------------------
st.header("🧩 Domain inputs (post model selection)")
if "res_df_base" in locals() and res_df_base is not None and len(res_df_base):
    # Features used in RF importance top-N
    topN = int(top_k_features)
    top_feats = list(base_top_features)[:topN]

    # All candidates = all X minus y
    all_x = [c for c in eda_df.columns if c != y_col]
    # Show only those NOT in Top-N and also not already a dom_* column
    non_top_candidates = [
        c for c in all_x
        if (c not in top_feats) and (not c.startswith(domain_prefix if domain_prefix else "dom_"))
    ]

    st.caption(f"Showing {len(non_top_candidates)} variable(s) NOT in Top-{topN} by RF importance.")

    dom_vars_post = st.multiselect(
        "Pick up to 5 variables to duplicate as dom_* (these will be considered in the next modeling run):",
        non_top_candidates, max_selections=5, key="dom_vars_post_ui"
    )

    col_add, col_reset = st.columns([1,1])
    with col_add:
        if st.button("➕ Add domain vars & re-run models", type="primary"):
            if dom_vars_post:
                # Save the chosen base columns in session_state for persistence
                chosen_bases = st.session_state.get("__dom_base_cols", [])
                # keep unique + preserve order
                for c in dom_vars_post:
                    if c not in chosen_bases:
                        chosen_bases.append(c)
                st.session_state["__dom_base_cols"] = chosen_bases

                # Duplicate immediately in this run as well (so user sees them now)
                added = []
                for c in dom_vars_post:
                    dom_name = f"{domain_prefix}{c}" if domain_prefix else f"dom_{c}"
                    if c in eda_df.columns and dom_name not in eda_df.columns:
                        eda_df[dom_name] = eda_df[c]
                        added.append(dom_name)

                st.success(f"Added domain columns: {added}. Re-running challengers to include them…")
                try:
                    st.rerun()
                except Exception:
                    st.experimental_rerun()
            else:
                st.info("Select at least one variable to add.")

    with col_reset:
        if st.button("🧹 Clear all domain picks"):
            st.session_state["__dom_base_cols"] = []
            st.success("Cleared all domain picks. Re-running without dom_* columns…")
            try:
                st.rerun()
            except Exception:
                st.experimental_rerun()
else:
    st.info("Run Base Modeling and pick an ACTIVE model first to see domain input options.")

# -------------------------------------------------------------
# Active
# -------------------------------------------------------------
active_champion_name = champion_name
active_champion_model = champion_model
active_feature_names = base_top_features

def rebuild_future_features_passthrough(fut_base: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    # No FE in this revision: select exactly the columns used by the model
    return fut_base.reindex(columns=feature_names)


# -------------------------------------------------------------
# X-SARIMA (Independent variables) — Forecast & Download (playground tab)
# -------------------------------------------------------------
if enable_x_sarima_tab and prep_df is not None:
    st.header("📈 X-SARIMA (Independent Variables) – Build future exogenous & download")
    exog_cols_all = [c for c in eda_df.columns if c != y_col]
    x_sel = st.multiselect("Select exogenous variables to forecast with SARIMA", exog_cols_all, default=active_feature_names)
    steps_x = int(st.number_input("X-SARIMA forecast steps", 1, 7*366, max(12, int(horizon_periods))))
    run_x = st.button("Run X-SARIMA")

    if run_x and len(x_sel):
        alpha = 1 - (river_pct/100.0)
        s = {"D":7,"MS":12,"QS":4,"YS":1}.get(freq, int(seasonal_period_x) if seasonal_period_x>0 else 0)
        fut_idx = pd.date_range(start=eda_df.index[-1], periods=steps_x+1, freq=freq)[1:]
        mean_df = pd.DataFrame(index=fut_idx)
        low_df  = pd.DataFrame(index=fut_idx)
        up_df   = pd.DataFrame(index=fut_idx)

        for var in x_sel:
            series = eda_df[var].dropna()
            if series.empty:
                st.warning(f"{var}: no data.")
                continue
            try:
                m = SARIMAX(series, order=(1,1,1),
                            seasonal_order=(1,1,1,s) if s>1 else (0,0,0,0),
                            enforce_stationarity=False, enforce_invertibility=False)
                res = m.fit(disp=False)
                fc = res.get_forecast(steps=steps_x)
                mn = fc.predicted_mean
                ci = fc.conf_int(alpha=alpha)
                mean_df[var] = mn.values
                low_df[var]  = ci.iloc[:,0].values
                up_df[var]   = ci.iloc[:,1].values
            except Exception as e:
                st.warning(f"SARIMA failed for {var}: {e}")

        # Pack a single wide CSV: var_lower, var_forecast, var_upper
        out = pd.DataFrame(index=fut_idx)
        for var in mean_df.columns:
            out[f"{var}_lower"]    = low_df[var]  if var in low_df.columns else mean_df[var]
            out[f"{var}_forecast"] = mean_df[var]
            out[f"{var}_upper"]    = up_df[var]   if var in up_df.columns else mean_df[var]

        st.write("Preview of X-SARIMA future exogenous:")
        st.dataframe(out.head())

        csv_buf = io.StringIO(); out.to_csv(csv_buf)
        st.download_button("Download X-SARIMA UL/Forecast/LL (wide CSV)", data=csv_buf.getvalue(),
                           file_name="x_sarima_exogenous.csv", mime="text/csv")

        st.info("You can upload this CSV later in **Forecast Controls → Optional: future exogenous X** to drive the dependent forecast.")


# -------------------------------------------------------------
# Forecast (uses active champion); optional corrected Y upload
# -------------------------------------------------------------
if prep_df is not None and active_champion_model is not None:
    st.header("📈 Forecast with scenarios (dependent)")

    # ---- Early guards to avoid NoneType errors ----
    if model_df_base is None or y_col not in model_df_base.columns:
        st.warning("Base modeling hasn't completed (or target column missing). "
                   "Please run Base Modeling and select an ACTIVE model first.")
        st.stop()

    if not isinstance(active_feature_names, (list, tuple)) or len(active_feature_names) == 0:
        st.warning("No active features available (Top-N list is empty). "
                   "Please ensure Base Modeling ran and Top-N features are selected.")
        st.stop()

    # Scenario choice
    scenario = st.radio(
        "Independent-variable scenario (drives the Y forecast)",
        ["Low", "Mid", "High"], index=1, horizontal=True
    )

    # ---- Ensure future_index exists ----
    if "future_index" not in locals():        
        future_index = ensure_future_index(globals().get("eda_df", None), horizon_periods, freq)


    # ---- Dynamic sample downloads (auto-filled with X-SARIMA mid if possible) ----
    from statsmodels.tsa.statespace.sarimax import SARIMAX as _SARIMAX_DL
    _idx = future_index

    # 1) Sample Excel: corrected dependent forecast (blank template)
    _sample_y = pd.DataFrame({"date": _idx, "forecast": np.nan, "lower": np.nan, "upper": np.nan})
    _buf_y = io.BytesIO()
    with pd.ExcelWriter(_buf_y, engine="openpyxl") as writer:
        _sample_y.to_excel(writer, index=False, sheet_name="CorrectedForecast")
    _buf_y.seek(0)
    st.download_button(
        label="📥 Download sample Excel: Corrected dependent forecast (date, forecast, lower, upper)",
        data=_buf_y,
        file_name="sample_corrected_forecast.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        help="Use this format if you want to override the dependent forecast."
    )

    # 2) Sample Excel: future exogenous (X) templates, based on finalized variables
    if isinstance(active_feature_names, (list, tuple)) and len(active_feature_names) > 0:
        st.caption(f"Finalized independent variables: {len(active_feature_names)} "
                   f"→ templates include exactly these columns.")

        # Try to auto-fill using X-SARIMA (mid). If not possible, leave NaN.
        _alpha_dl = 1 - (river_pct / 100.0)
        _s_dl = {"D":7, "MS":12, "QS":4, "YS":1}.get(freq, 12)

        _fut_mean = pd.DataFrame(index=_idx)
        _fut_low  = pd.DataFrame(index=_idx)
        _fut_up   = pd.DataFrame(index=_idx)

        _can = model_df_base is not None and not model_df_base.empty
        _hist = model_df_base.dropna() if _can else None
        if _can and _hist is not None and not _hist.empty:
            for var in active_feature_names:
                if var not in _hist.columns:  # missing in history
                    continue
                _series = _hist[var].dropna()
                if _series.empty:
                    continue
                try:
                    _m = _SARIMAX_DL(_series, order=(1,1,1),
                                     seasonal_order=(1,1,1,_s_dl) if _s_dl>1 else (0,0,0,0),
                                     enforce_stationarity=False, enforce_invertibility=False)
                    _res = _m.fit(disp=False)
                    _fc = _res.get_forecast(steps=len(_idx))
                    _mn = _fc.predicted_mean
                    _fut_mean[var] = _mn.values
                    try:
                        _ci = _fc.conf_int(alpha=_alpha_dl)
                        _fut_low[var]  = _ci.iloc[:, 0].values
                        _fut_up[var]   = _ci.iloc[:, 1].values
                    except Exception:
                        pass
                except Exception:
                    pass

        # (A) Central-only: one column per finalized var
        _central_cols = {"date": _idx}
        for v in active_feature_names:
            _central_cols[v] = _fut_mean[v].values if v in _fut_mean.columns and _fut_mean[v].notna().any() else np.nan
        _sample_x_central = pd.DataFrame(_central_cols)
        _buf_x1 = io.BytesIO()
        with pd.ExcelWriter(_buf_x1, engine="openpyxl") as writer:
            _sample_x_central.to_excel(writer, index=False, sheet_name="FutureExogenous")
        _buf_x1.seek(0)
        st.download_button(
            label="📥 Download sample Excel: Future exogenous (central only — auto-filled with X-SARIMA mid if available)",
            data=_buf_x1,
            file_name="sample_future_exogenous_central.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            help="One column per finalized variable (+ date). Pre-filled with SARIMA mid; otherwise left blank."
        )

        # (B) Bands template: lower/forecast/upper per var
        with st.expander("Advanced: Sample with UL/Mid/LL columns (auto-filled where possible)", expanded=False):
            _full_cols = {"date": _idx}
            for v in active_feature_names:
                _full_cols[f"{v}_lower"]    = _fut_low[v].values  if v in _fut_low.columns  else np.nan
                _full_cols[f"{v}_forecast"] = _fut_mean[v].values if v in _fut_mean.columns else np.nan
                _full_cols[f"{v}_upper"]    = _fut_up[v].values   if v in _fut_up.columns   else np.nan
            _sample_x_full = pd.DataFrame(_full_cols)
            _buf_x2 = io.BytesIO()
            with pd.ExcelWriter(_buf_x2, engine="openpyxl") as writer:
                _sample_x_full.to_excel(writer, index=False, sheet_name="FutureExogenousBands")
            _buf_x2.seek(0)
            st.download_button(
                label="📥 Download sample Excel: Future exogenous with bands (auto-filled where available)",
                data=_buf_x2,
                file_name="sample_future_exogenous_with_bands.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                help="Three columns per variable: lower/forecast/upper. Missing series left blank."
            )
    else:
        st.info("No finalized independent variables yet. Run Base Modeling and pick an ACTIVE model to populate the X templates.")

    # ---- Corrected dependent forecast (optional upload) ----
# ---- Corrected dependent forecast (optional upload) ----
# ---- Corrected dependent forecast (optional upload) OR wide X bands ----
corrected_y_file = st.file_uploader(
    "Upload corrected dependent forecast (CSV/Excel/JSON) [columns: date, forecast, (optional) lower, upper] "
    "— or upload X bands (var_lower/forecast/upper).",
    type=["csv","xlsx","xls","json"], key="correctedy"
)

# these globals may already exist; we create if needed
if "future_index" not in locals():
    future_index = ensure_future_index(globals().get("eda_df", pd.DataFrame()), horizon_periods, freq)


# containers we may fill from upload (if user provides wide X file)
uploaded_fut_mean = None
uploaded_fut_low  = None
uploaded_fut_up   = None

corrected_df = None  # for true corrected Y

def _normcols(df: pd.DataFrame) -> pd.DataFrame:
    new = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        cl = re.sub(r"\s+", " ", cl)         # compress spaces
        cl = cl.replace(" ", "_")            # spaces -> underscore
        cl = re.sub(r"_+", "_", cl)          # collapse multiple underscores
        new[c] = cl
    return df.rename(columns=new)

def _strip_suffix(col: str, suffixes=(" _lower"," _forecast"," _upper","_lower","_forecast","_upper")) -> str:
    name = col
    for sfx in suffixes:
        if name.endswith(sfx):
            name = name[: -len(sfx)]
    return name

if corrected_y_file is not None:
    try:
        cdf = read_any(corrected_y_file)
        if cdf is None or len(cdf) == 0:
            raise ValueError("Could not read file (unsupported format or empty).")

        with st.expander("🔎 Preview of uploaded file (raw)", expanded=False):
            st.write("Raw columns:", list(cdf.columns))
            st.dataframe(cdf.head())

        # set datetime index
        # try exact date_col, else 'date' (case-insensitive), else first col
        _cols_lower = [str(c).strip().lower() for c in cdf.columns]
        if date_col in cdf.columns:
            dc = date_col
        elif "date" in _cols_lower:
            dc = cdf.columns[_cols_lower.index("date")]
        else:
            dc = cdf.columns[0]
        cdf[dc] = pd.to_datetime(cdf[dc], errors="coerce")
        cdf = cdf.dropna(subset=[dc]).sort_values(dc).set_index(dc)

        # normalize names
        cdf = _normcols(cdf)

        # ---- CASE A: WIDE X bands file (var_lower/forecast/upper) ----
        x_fore_cols = [c for c in cdf.columns if c.endswith("_forecast")]
        if len(x_fore_cols) >= 1:
            # Build fut_mean/low/up for exogenous from this file, aligned to future_index
            all_cols = set(cdf.columns)
            # map normalized feature names for matching (case-insensitive)
            def _normname(s): return _normcols(pd.DataFrame(columns=[s])).columns[0]
            # build a lookup from normalized active features to actual active feature names
            norm2actual = { _normname(v): v for v in active_feature_names }

            # Prepare frames
            uploaded_fut_mean = pd.DataFrame(index=future_index)
            uploaded_fut_low  = pd.DataFrame(index=future_index)
            uploaded_fut_up   = pd.DataFrame(index=future_index)

            used = []
            for fc in x_fore_cols:
                base = _strip_suffix(fc)
                # try to map base to an actual model feature
                target_key = base
                if base not in norm2actual:
                    # also try uppercase/lowercase-insensitive by stripping extra underscores
                    base2 = base.replace("__","_")
                    if base2 in norm2actual:
                        target_key = base2
                    else:
                        # if the upload includes dom_ prefix, try both ways
                        base3 = f"dom_{base2}"
                        if base3 in norm2actual:
                            target_key = base3
                if target_key not in norm2actual:
                    # couldn't map this uploaded var to an active feature; skip
                    continue

                actual_feat = norm2actual[target_key]
                uploaded_fut_mean[actual_feat] = cdf[fc].reindex(future_index)

                lo_name = base + "_lower"
                up_name = base + "_upper"
                lo_name2 = base.replace("__","_") + "_lower"
                up_name2 = base.replace("__","_") + "_upper"

                lo_col = lo_name if lo_name in all_cols else (lo_name2 if lo_name2 in all_cols else None)
                up_col = up_name if up_name in all_cols else (up_name2 if up_name2 in all_cols else None)

                if lo_col:
                    uploaded_fut_low[actual_feat] = cdf[lo_col].reindex(future_index)
                if up_col:
                    uploaded_fut_up[actual_feat]  = cdf[up_col].reindex(future_index)
                used.append(actual_feat)

            if uploaded_fut_mean.shape[1] == 0:
                raise ValueError(
                    "Detected *_forecast columns, but none matched the ACTIVE model's features. "
                    f"Active features (normalized): {list(norm2actual.keys())}"
                )

            with st.expander("✅ Parsed X bands from upload (will drive Y forecast)", expanded=False):
                st.write("Mapped features:", used)
                st.dataframe(uploaded_fut_mean.head())

            st.success("Using uploaded X bands to drive the dependent forecast.")
            corrected_df = None  # ensure we don't treat as corrected-Y
        else:
            # ---- CASE B: Corrected dependent Y (must have forecast or alias) ----
            y_aliases = [str(y_col).strip().lower().replace(" ", "_")] if y_col else []
            forecast_aliases = ["forecast","yhat","y_hat","mid","median","point","pred","prediction", *y_aliases]
            lower_aliases    = ["lower","lcl","lo","p10","q10","p05","q05","lower_ci","lo_ci"]
            upper_aliases    = ["upper","ucl","hi","p90","q90","p95","q95","upper_ci","hi_ci"]

            def _pick(cols, aliases):
                for a in aliases:
                    if a in cols: return a
                return None

            cols = set(cdf.columns)
            fcol = _pick(cols, forecast_aliases)
            lcol = _pick(cols, lower_aliases)
            ucol = _pick(cols, upper_aliases)

            if fcol is None:
                # fallback: single numeric column
                num_only = cdf.select_dtypes(include=[np.number])
                if num_only.shape[1] == 1:
                    fcol = num_only.columns[0]
            if fcol is None:
                raise ValueError(f"No 'forecast' column found. Acceptable names: {forecast_aliases}. "
                                 f"Your normalized columns: {list(cdf.columns)}")

            keep = [fcol] + [c for c in [lcol, ucol] if c]
            corrected_df = cdf[keep].copy().rename(columns={fcol:"forecast"})
            if lcol: corrected_df.rename(columns={lcol:"lower"}, inplace=True)
            if ucol: corrected_df.rename(columns={ucol:"upper"}, inplace=True)

            corrected_df = corrected_df.reindex(future_index)
            for nm in list(corrected_df.columns):
                if isinstance(corrected_df[nm], pd.DataFrame):
                    corrected_df[nm] = corrected_df[nm].iloc[:, 0]
            if "lower" not in corrected_df.columns:
                corrected_df["lower"] = corrected_df["forecast"]
            if "upper" not in corrected_df.columns:
                corrected_df["upper"] = corrected_df["forecast"]

            with st.expander("✅ Parsed corrected Y (normalized)", expanded=False):
                st.dataframe(corrected_df.head())

            st.success("Corrected dependent forecast loaded and will override the plot if present.")
    except Exception as e:
        corrected_df = None
        uploaded_fut_mean = uploaded_fut_low = uploaded_fut_up = None
        st.error(f"Could not parse upload: {e}")

    # ---- Final X-SARIMA of independent variables for the chosen horizon ----
    alpha = 1 - (river_pct / 100.0)
    s = {"D":7, "MS":12, "QS":4, "YS":1}.get(freq, 12)

    fut_mean = pd.DataFrame(index=future_index)
    fut_low  = pd.DataFrame(index=future_index)
    fut_up   = pd.DataFrame(index=future_index)

    hist_source = model_df_base.dropna()
    missing_cols = [c for c in active_feature_names if c not in hist_source.columns]
    if missing_cols:
        st.warning(f"The active model expects {len(active_feature_names)} features, but these are missing from history: {missing_cols}. Forecast will skip them.")

    for var in active_feature_names:
        if var not in hist_source.columns:
            continue
        series = hist_source[var].dropna()
        if series.empty:
            st.warning(f"{var}: no data to fit SARIMA.")
            continue
        try:
            m = SARIMAX(series, order=(1,1,1),
                        seasonal_order=(1,1,1,s) if s>1 else (0,0,0,0),
                        enforce_stationarity=False, enforce_invertibility=False)
            res = m.fit(disp=False)
            fc = res.get_forecast(steps=len(future_index))
            mn = fc.predicted_mean
            ci = fc.conf_int(alpha=alpha)
            fut_mean[var] = mn.values
            if isinstance(ci, pd.DataFrame) and ci.shape[1] >= 2:
                fut_low[var]  = ci.iloc[:, 0].values
                fut_up[var]   = ci.iloc[:, 1].values
            else:
                fut_low[var] = mn.values
                fut_up[var]  = mn.values
        except Exception as e:
            st.warning(f"SARIMA failed for {var}: {e}")

    # ---- Build Y scenarios from X scenarios ----
    forecast_df = None
    if len(fut_mean.columns) > 0:
        X_mid = rebuild_future_features_passthrough(fut_mean, active_feature_names)
        y_mid = active_champion_model.predict(X_mid)

        y_lo = y_mid
        y_hi = y_mid

        if len(fut_low.columns) > 0:
            X_lo = rebuild_future_features_passthrough(fut_low, active_feature_names)
            y_lo = active_champion_model.predict(X_lo)
        if len(fut_up.columns) > 0:
            X_hi = rebuild_future_features_passthrough(fut_up, active_feature_names)
            y_hi = active_champion_model.predict(X_hi)

        if scenario == "Low":
            y_fore = y_lo
        elif scenario == "High":
            y_fore = y_hi
        else:
            y_fore = y_mid

        forecast_df = pd.DataFrame(
            {"lower": y_lo, "forecast": y_fore, "upper": y_hi},
            index=future_index
        )

    # ---- If corrected_df present, override forecast_df ----
    if corrected_df is not None:
        forecast_df = corrected_df.copy()
        # ensure single 'forecast' column is a Series
        if "forecast" in forecast_df.columns and isinstance(forecast_df["forecast"], pd.DataFrame):
            forecast_df["forecast"] = forecast_df["forecast"].iloc[:, 0]
        # fill lower/upper from forecast if missing
        if "lower" not in forecast_df.columns:
            src = forecast_df["forecast"]
            if isinstance(src, pd.DataFrame):
                src = src.iloc[:, 0]
            forecast_df["lower"] = src
        if "upper" not in forecast_df.columns:
            src = forecast_df["forecast"]
            if isinstance(src, pd.DataFrame):
                src = src.iloc[:, 0]
            forecast_df["upper"] = src

    # ---- Plot & download ----
    if forecast_df is not None:
        fig_fc = go.Figure()
        hist_df = model_df_base[[y_col]]
        fig_fc.add_trace(go.Scatter(x=hist_df.index, y=hist_df[y_col], mode='lines', name='Actual'))
        fig_fc.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df['forecast'], mode='lines', name='Forecast'))
        fig_fc.add_trace(go.Scatter(
            x=list(forecast_df.index)+list(forecast_df.index[::-1]),
            y=list(forecast_df['upper'])+list(forecast_df['lower'][::-1]),
            fill='toself', opacity=0.2, name=f"{river_pct}% band"
        ))
        fig_fc.update_layout(title=f"Forecast – {active_champion_name} (Scenario: {scenario})",
                             xaxis_title="Date", yaxis_title=y_col)
        st.plotly_chart(fig_fc, use_container_width=True)

        csv_buf = io.StringIO()
        out_df = pd.concat([hist_df, forecast_df.rename(columns={"forecast": f"{y_col}_forecast"})], axis=0)
        out_df.to_csv(csv_buf)
        st.download_button("Download Actual+Forecast CSV", data=csv_buf.getvalue(), file_name="actuals_forecast.csv", mime="text/csv")


# -------------------------------------------------------------
# Dependent Y-SARIMA — with UL/Mid/LL download
# -------------------------------------------------------------
if enable_y_sarima_tab and prep_df is not None and y_col in prep_df.columns:
    st.header("📈 Dependent SARIMA (Univariate Y)")
    series_y = prep_df[y_col].dropna()
    run_y = st.button("Run Y-SARIMA Grid")
    if run_y:
        best_aic = np.inf; best_order=None; best_seasonal=None; best_model=None
        s = int(seasonal_period_y) if seasonal_period_y > 0 else 0
        for p in range(p_max_y+1):
            for d in range(d_max_y+1):
                for q in range(q_max_y+1):
                    if s > 0:
                        for P in range(P_max_y+1):
                            for D in range(D_max_y+1):
                                for Q in range(Q_max_y+1):
                                    try:
                                        res = SARIMAX(series_y, order=(p,d,q), seasonal_order=(P,D,Q,s),
                                                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                                        if res.aic < best_aic:
                                            best_aic, best_order, best_seasonal, best_model = res.aic, (p,d,q), (P,D,Q,s), res
                                    except Exception:
                                        pass
                    else:
                        try:
                            res = SARIMAX(series_y, order=(p,d,q), seasonal_order=(0,0,0,0),
                                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                            if res.aic < best_aic:
                                best_aic, best_order, best_seasonal, best_model = res.aic, (p,d,q), (0,0,0,0), res
                        except Exception:
                            pass
        if best_model is None:
            st.error("No SARIMA model converged for Y.")
        else:
            st.success(f"Best Y-SARIMA: order={best_order}, seasonal={best_seasonal}, AIC={fmt(best_aic)}")
            fitted = best_model.fittedvalues
            fig_fit = go.Figure()
            fig_fit.add_trace(go.Scatter(x=series_y.index, y=series_y.values, mode='lines', name='Actual'))
            fig_fit.add_trace(go.Scatter(x=fitted.index, y=fitted.values, mode='lines', name='Fitted'))
            fig_fit.update_layout(title="Y-SARIMA – In-sample fit", xaxis_title="Date", yaxis_title=y_col)
            st.plotly_chart(fig_fit, use_container_width=True)

            steps = int(st.number_input("Y-SARIMA forecast steps", 1, 7*366, max(12, int(horizon_periods))))
            alpha_y = 1 - (river_pct/100.0)
            fc = best_model.get_forecast(steps=steps)
            pred = fc.predicted_mean; conf = fc.conf_int(alpha=alpha_y)

            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(x=series_y.index, y=series_y.values, mode='lines', name='Actual'))
            fig_fc.add_trace(go.Scatter(x=pred.index, y=pred.values, mode='lines', name='Y-SARIMA Forecast'))
            fig_fc.add_trace(go.Scatter(x=conf.index, y=conf.iloc[:,0], mode='lines', name='Lower CI', line=dict(dash='dash')))
            fig_fc.add_trace(go.Scatter(x=conf.index, y=conf.iloc[:,1], mode='lines', name='Upper CI', line=dict(dash='dash')))
            fig_fc.update_layout(title="Y-SARIMA – Forecast", xaxis_title="Date", yaxis_title=y_col)
            st.plotly_chart(fig_fc, use_container_width=True)

            out_y = pd.DataFrame({
                "lower": conf.iloc[:,0].values,
                "forecast": pred.values,
                "upper": conf.iloc[:,1].values
            }, index=pred.index)
            csv_buf = io.StringIO(); out_y.to_csv(csv_buf)
            st.download_button("Download Y-SARIMA UL/Forecast/LL CSV", data=csv_buf.getvalue(),
                               file_name=f"{y_col}_sarima_ul_mid_ll.csv", mime="text/csv")


# -------------------------------------------------------------
# Downloads: EDA bundle
# -------------------------------------------------------------
if prep_df is not None:
    st.subheader("📦 Download EDA bundle")
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as zf:
        desc_csv = eda_df.describe().T.to_csv()
        zf.writestr("describe.csv", desc_csv)
        if correlation_img is not None: zf.writestr("correlation_heatmap.png", correlation_img.getvalue())
        if decomp_img is not None:      zf.writestr("decomposition.png",      decomp_img.getvalue())
        for i, img in enumerate(extra_imgs, 1): zf.writestr(f"extra_plot_{i}.png", img.getvalue())
    bundle.seek(0)
    st.download_button("Download EDA ZIP", data=bundle, file_name="eda_bundle.zip", mime="application/zip")


# -------------------------------------------------------------
# Footer
# -------------------------------------------------------------
st.markdown("---")
st.caption(
    "Notes: 1) Domain picks duplicate chosen X as dom_* and feed challengers. "
    "2) Final forecast uses X-SARIMA Low/Mid/High scenarios over the selected horizon. "
    "3) Full metrics include Train/Test MAPE and R². 4) Y-SARIMA tab provides UL/Mid/LL and download."
)
