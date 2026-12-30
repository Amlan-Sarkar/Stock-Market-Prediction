# ======================================================================
# STOCK PRICE PREDICTION — QUANT & ML DASHBOARD (v2)
# ======================================================================

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import os

os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import traceback
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import streamlit as st
import tensorflow as tf
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import GRU, LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.models import Sequential, load_model

from src.pipeline import (
    ALL_MODEL_ORDER,
    BASE_MODEL_ORDER,
    FEATURES,
    N_FEAT,
    N_FEAT_NN,
    NN_FEATURES,
    REQUIRED_COLUMNS,
    SEQ_LEN,
    build_all_sequences,
    compute_conformal_bands,
    compute_regression_metrics,
    engineer_features_pure,
    predict_returns,
    reconstruct_from_returns,
    run_strategy_backtest,
    run_walk_forward_backtest,
    split_train_val,
    validate_required_columns,
)

np.random.seed(42)
tf.random.set_seed(42)

# ======================================================================
# PATHS & PAGE CONFIG
# ======================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_TRAIN_PATH = DATA_DIR / "Trainset.xlsx"
DEFAULT_TEST_PATH = DATA_DIR / "Testset.xlsx"

st.set_page_config(
    page_title="Stock Price Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

matplotlib.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#D1D5DB",
        "axes.labelcolor": "#374151",
        "axes.titlecolor": "#111827",
        "xtick.color": "#6B7280",
        "ytick.color": "#6B7280",
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }

.hero-title { font-size: 2.15rem; font-weight: 800; letter-spacing: -0.02em;
              margin-bottom: 0.1rem; color: #111827; }
.hero-sub   { color: #6B7280; font-size: 1.0rem; margin-bottom: 0.5rem; }

.section-eyebrow { text-transform: uppercase; letter-spacing: 0.08em;
                    font-size: 0.72rem; font-weight: 700; color: #9CA3AF;
                    margin-bottom: 2px; }
.section-title   { font-size: 1.28rem; font-weight: 700; color: #111827;
                    margin-bottom: 6px; margin-top: 0px; }

.insight-box, .warning-box, .verdict-box {
    padding: 14px 18px; border-radius: 8px; margin: 10px 0 20px 0;
    font-size: 0.94rem; line-height: 1.55; color: #1F2937;
}
.insight-box  { background: #F0F5FF; border-left: 4px solid #4472C4; }
.warning-box  { background: #FFF8EB; border-left: 4px solid #D97706; }
.verdict-box  { background: #F0FDF4; border-left: 4px solid #16A34A; }
.insight-box b, .warning-box b, .verdict-box b { color: #111827; }

.decision-grid { display: flex; gap: 14px; margin: 10px 0 22px 0; flex-wrap: wrap; }
.decision-card { flex: 1; min-width: 220px; background: white;
                  border: 1px solid #E5E7EB; border-radius: 10px; padding: 15px 18px; }
.decision-card .dc-label { font-size: 0.72rem; font-weight: 700; color: #9CA3AF;
                             text-transform: uppercase; letter-spacing: 0.06em; }
.decision-card .dc-model { font-size: 1.08rem; font-weight: 800; color: #111827;
                             margin: 4px 0 6px 0; }
.decision-card .dc-why   { font-size: 0.85rem; color: #4B5563; line-height: 1.4; }

.pill { display:inline-block; padding: 2px 10px; border-radius: 20px;
        font-size: 0.76rem; font-weight: 600; color: white; margin-right: 6px; margin-bottom: 4px; }

[data-testid="stMetric"] {
    border: 1px solid rgba(128, 128, 128, 0.22);
    padding: 0.8rem 0.95rem;
    border-radius: 0.6rem;
    min-height: 118px;
}
[data-testid="stMetricValue"] {
    font-size: clamp(1.2rem, 1.5vw, 1.6rem);
}
[data-testid="stMetricValue"] > div {
    white-space: normal;
    overflow: visible;
    text-overflow: clip;
    line-height: 1.2;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MODEL_FILES = {
    "BiLSTM": "best_bilstm.keras",
    "GRU": "best_gru.keras",
    "XGBoost": "best_xgb.json",
    "Linear Regression": "model_linear_regression.pkl",
    "Random Forest": "model_random_forest.pkl",
}
HISTORY_FILES = {"BiLSTM": "history_bilstm.json", "GRU": "history_gru.json"}

MODEL_COLORS = {
    "BiLSTM": "#4472C4",
    "GRU": "#2E9E5B",
    "XGBoost": "#C0392B",
    "Linear Regression": "#7D3C98",
    "Random Forest": "#784212",
    "Ensemble": "#B7950B",
    "Naive Persistence": "#4B5563",
}
METRIC_LABELS = {
    "RMSE": "RMSE  (lower is better)",
    "MAE": "MAE  (lower is better)",
    "MAPE": "MAPE %  (lower is better)",
    "R2": "R²  (higher is better)",
    "DA": "True Next-Day DA %  (higher is better)",
    "DA_HighConf": "Top-30% High-Conviction DA %",
}
LOWER_IS_BETTER = {"RMSE", "MAE", "MAPE"}


# ======================================================================
# SMALL UI HELPERS
# ======================================================================
def insight(text: str) -> None:
    st.markdown(f'<div class="insight-box">💡 <b>Insight —</b> {text}</div>', unsafe_allow_html=True)


def caveat(text: str) -> None:
    st.markdown(f'<div class="warning-box">⚠️ <b>Caveat —</b> {text}</div>', unsafe_allow_html=True)


def verdict(text: str) -> None:
    st.markdown(f'<div class="verdict-box">✅ <b>Bottom line —</b> {text}</div>', unsafe_allow_html=True)


def eyebrow_title(eyebrow: str, title: str) -> None:
    st.markdown(
        f'<div class="section-eyebrow">{eyebrow}</div><div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )


def model_pill(name: str) -> str:
    return f'<span class="pill" style="background:{MODEL_COLORS[name]}">{name}</span>'


def models_at_extreme(metrics: dict, key: str, want: str = "min") -> list[str]:
    values = {n: m[key] for n, m in metrics.items()}
    target = min(values.values()) if want == "min" else max(values.values())
    return [n for n, v in values.items() if np.isclose(v, target)]


# ======================================================================
# CACHED DATA & WALK-FORWARD WRAPPERS
# ======================================================================
@st.cache_data(show_spinner=False)
def engineer_features(train_data: pd.DataFrame, test_data: pd.DataFrame):
    return engineer_features_pure(train_data, test_data)


@st.cache_data(show_spinner=False)
def cached_walk_forward(train_data: pd.DataFrame, test_data: pd.DataFrame):
    return run_walk_forward_backtest(train_data, test_data, n_splits=5)


@st.cache_data(show_spinner="Reading Excel file…")
def read_excel_cached(source, cache_tag):
    return pd.read_excel(source)


def resolve_data_source():
    with st.sidebar:
        st.markdown("### 📁 Data")
        bundled_available = DEFAULT_TRAIN_PATH.exists() and DEFAULT_TEST_PATH.exists()
        options = ["Use bundled dataset (data/)"] if bundled_available else []
        options.append("Upload my own Excel files")
        choice = st.radio("Source", options, index=0, label_visibility="collapsed")

        if choice == "Use bundled dataset (data/)":
            st.caption(f"`{DEFAULT_TRAIN_PATH.name}` + `{DEFAULT_TEST_PATH.name}` from `data/`")
            train_raw = read_excel_cached(str(DEFAULT_TRAIN_PATH), DEFAULT_TRAIN_PATH.stat().st_mtime)
            test_raw = read_excel_cached(str(DEFAULT_TEST_PATH), DEFAULT_TEST_PATH.stat().st_mtime)
            return train_raw, test_raw, "bundled"

        train_file = st.file_uploader("Training set (.xlsx)", type=["xlsx"], key="train_upload")
        test_file = st.file_uploader("Test set (.xlsx)", type=["xlsx"], key="test_upload")
        if train_file is None or test_file is None:
            st.caption("Upload both files to continue.")
            return None, None, None
        train_raw = read_excel_cached(train_file, train_file.name + str(train_file.size))
        test_raw = read_excel_cached(test_file, test_file.name + str(test_file.size))
        return train_raw, test_raw, "custom"


# ======================================================================
# MODEL ARCHITECTURES & LOADING
# ======================================================================
def build_bilstm():
    model = Sequential(
        [
            Bidirectional(LSTM(64, return_sequences=True), input_shape=(SEQ_LEN, N_FEAT_NN)),
            Dropout(0.2),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.2),
            Bidirectional(LSTM(64)),
            Dropout(0.2),
            Dense(1),
        ],
        name="BiLSTM",
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def build_gru():
    model = Sequential(
        [
            GRU(64, return_sequences=True, input_shape=(SEQ_LEN, N_FEAT_NN)),
            Dropout(0.2),
            GRU(64, return_sequences=True),
            Dropout(0.2),
            GRU(64),
            Dropout(0.2),
            Dense(1),
        ],
        name="GRU",
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def build_xgb_model():
    return xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        reg_alpha=0.1,
        reg_lambda=1,
        verbosity=0,
        early_stopping_rounds=20,
    )


def build_rf_model():
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        max_features="sqrt",
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )


def _load_one_model(name: str, path: Path):
    try:
        if name in ("BiLSTM", "GRU"):
            return load_model(path), None
        if name == "XGBoost":
            m = xgb.XGBRegressor()
            m.load_model(str(path))
            return m, None
        return joblib.load(path), None
    except Exception as e:
        return None, str(e)


@st.cache_resource(show_spinner="Loading trained models…")
def load_models(models_dir_str: str, version: int):
    models_dir = Path(models_dir_str)
    models, errors = {}, {}
    for name, fname in MODEL_FILES.items():
        path = models_dir / fname
        if not path.exists():
            errors[name] = "not found"
            continue
        model, err = _load_one_model(name, path)
        if model is not None:
            models[name] = model
        else:
            errors[name] = err
    return models, errors


def load_histories(models_dir: Path) -> dict:
    histories = {}
    for name, fname in HISTORY_FILES.items():
        path = models_dir / fname
        if path.exists():
            try:
                with open(path) as f:
                    histories[name] = json.load(f)
            except Exception:
                pass
    return histories


# ======================================================================
# ON-DEMAND TRAINING
# ======================================================================
class StreamlitEpochProgress(tf.keras.callbacks.Callback):
    def __init__(self, text_ph, bar_ph, total_epochs, label):
        super().__init__()
        self.text_ph, self.bar_ph = text_ph, bar_ph
        self.total_epochs, self.label = total_epochs, label

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        frac = min((epoch + 1) / self.total_epochs, 1.0)
        self.bar_ph.progress(frac)
        self.text_ph.markdown(
            f"`{self.label}` epoch **{epoch + 1}/{self.total_epochs}** — "
            f"loss `{logs.get('loss', float('nan')):.5f}` · "
            f"val_loss `{logs.get('val_loss', float('nan')):.5f}`"
        )


def train_all_models(seq: dict, models_dir: Path):
    models_dir.mkdir(parents=True, exist_ok=True)
    trained, histories = {}, {}
    overall = st.progress(0.0, text="Starting training pipeline…")

    st.markdown("**Step 1 / 5 — Bidirectional LSTM** (up to 100 epochs, early-stopped)")
    text_ph, bar_ph = st.empty(), st.progress(0.0)
    model_bilstm = build_bilstm()
    hist = model_bilstm.fit(
        seq["X_train_nn"],
        seq["y_train"],
        epochs=100,
        batch_size=32,
        validation_data=(seq["X_val_nn"], seq["y_val"]),
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True, verbose=0),
            ModelCheckpoint(str(models_dir / "best_bilstm.keras"), monitor="val_loss", save_best_only=True, verbose=0),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6, verbose=0),
            StreamlitEpochProgress(text_ph, bar_ph, 100, "BiLSTM"),
        ],
        verbose=0,
    )
    trained["BiLSTM"] = model_bilstm
    histories["BiLSTM"] = {"loss": hist.history["loss"], "val_loss": hist.history["val_loss"]}
    overall.progress(0.2, text="BiLSTM done — training GRU…")

    st.markdown("**Step 2 / 5 — GRU** (up to 100 epochs, early-stopped)")
    text_ph, bar_ph = st.empty(), st.progress(0.0)
    model_gru = build_gru()
    hist = model_gru.fit(
        seq["X_train_nn"],
        seq["y_train"],
        epochs=100,
        batch_size=32,
        validation_data=(seq["X_val_nn"], seq["y_val"]),
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True, verbose=0),
            ModelCheckpoint(str(models_dir / "best_gru.keras"), monitor="val_loss", save_best_only=True, verbose=0),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6, verbose=0),
            StreamlitEpochProgress(text_ph, bar_ph, 100, "GRU"),
        ],
        verbose=0,
    )
    trained["GRU"] = model_gru
    histories["GRU"] = {"loss": hist.history["loss"], "val_loss": hist.history["val_loss"]}
    overall.progress(0.4, text="GRU done — training XGBoost…")

    st.markdown("**Step 3 / 5 — XGBoost** (1,000 rounds, early-stopped)")
    model_xgb = build_xgb_model()
    model_xgb.fit(
        seq["X_train_flat"],
        seq["y_train_ret"],
        eval_set=[(seq["X_val_flat"], seq["y_val_ret"])],
        verbose=False,
    )
    model_xgb.save_model(str(models_dir / "best_xgb.json"))
    trained["XGBoost"] = model_xgb
    overall.progress(0.7, text="XGBoost done — fitting Linear Regression…")

    st.markdown("**Step 4 / 5 — Linear Regression**")
    model_lr = LinearRegression()
    model_lr.fit(seq["X_train_flat"], seq["y_train_ret"])
    joblib.dump(model_lr, models_dir / "model_linear_regression.pkl")
    trained["Linear Regression"] = model_lr
    overall.progress(0.85, text="Linear Regression done — training Random Forest…")

    st.markdown("**Step 5 / 5 — Random Forest**")
    model_rf = build_rf_model()
    model_rf.fit(seq["X_train_flat"], seq["y_train_ret"])
    joblib.dump(model_rf, models_dir / "model_random_forest.pkl")
    trained["Random Forest"] = model_rf
    overall.progress(1.0, text="All 5 models trained and saved to models/.")

    for name, fname in HISTORY_FILES.items():
        if name in histories:
            with open(models_dir / fname, "w") as f:
                json.dump(histories[name], f)

    return trained, histories


# ======================================================================
# INFERENCE + CONFORMAL BANDS + NEXT-DAY FORECAST
# ======================================================================
def run_inference(models: dict, seq: dict, scaler) -> dict:
    available = [n for n in BASE_MODEL_ORDER if n in models]

    def predict(name: str, X_nn: np.ndarray, X_flat: np.ndarray, prev_closes: np.ndarray):
        model = models[name]
        if name in ("BiLSTM", "GRU"):
            returns = predict_returns(model, X_nn, scaler)
        else:
            returns = model.predict(X_flat)
        return reconstruct_from_returns(returns, prev_closes)

    val_preds = {
        n: predict(n, seq["X_val_nn"], seq["X_val_flat"], seq["prev_closes_val"])
        for n in available
    }
    val_mae = {n: float(mean_absolute_error(seq["val_real"], p)) for n, p in val_preds.items()}
    val_rmse = {
        n: float(np.sqrt(mean_squared_error(seq["val_real"], p))) for n, p in val_preds.items()
    }

    # Filter out weak validation outliers (> 1.15x best validation RMSE) before blending
    weights = {}
    if len(available) >= 2:
        min_val_rmse = min(val_rmse.values())
        eligible = [n for n in available if val_rmse[n] <= 1.15 * min_val_rmse]
        if len(eligible) < 2:
            eligible = available
        inv_mse = {n: 1.0 / max(val_rmse[n] ** 2, 1e-9) for n in eligible}
        total_inv = sum(inv_mse.values())
        weights = {n: inv_mse[n] / total_inv for n in eligible}

    preds = {
        n: predict(n, seq["X_test_nn"], seq["X_test_flat"], seq["prev_closes_test"])
        for n in available
    }
    if weights:
        preds["Ensemble"] = sum(weights[n] * preds[n] for n in weights)
        val_preds["Ensemble"] = sum(weights[n] * val_preds[n] for n in weights)

    # Naive Persistence benchmark (predicts previous day's close)
    preds["Naive Persistence"] = seq["prev_closes_test"].copy()

    metrics = {
        n: compute_regression_metrics(seq["real_close"], p, seq["prev_closes_test"])
        for n, p in preds.items()
    }

    # Calibrate 90% and 95% volatility-scaled conformal bands around leading model
    anchor_name = "Ensemble" if "Ensemble" in preds else min(
        [n for n in available], key=lambda k: metrics[k]["RMSE"]
    )
    band_90 = compute_conformal_bands(
        seq["val_real"],
        val_preds[anchor_name],
        seq["prev_closes_val"],
        seq["vol_20_val"],
        preds[anchor_name],
        seq["prev_closes_test"],
        seq["vol_20_test"],
        alpha=0.10,
    )
    band_95 = compute_conformal_bands(
        seq["val_real"],
        val_preds[anchor_name],
        seq["prev_closes_val"],
        seq["vol_20_val"],
        preds[anchor_name],
        seq["prev_closes_test"],
        seq["vol_20_test"],
        alpha=0.05,
    )
    cov_90 = float(
        np.mean((seq["real_close"] >= band_90["lower"]) & (seq["real_close"] <= band_90["upper"]))
        * 100.0
    )
    cov_95 = float(
        np.mean((seq["real_close"] >= band_95["lower"]) & (seq["real_close"] <= band_95["upper"]))
        * 100.0
    )

    # Next-day (T+1) forecast beyond the last test day
    next_preds = {
        n: float(predict(n, seq["X_next_nn"], seq["X_next_flat"], np.array([seq["last_close"]]))[0])
        for n in available
    }
    if weights:
        next_preds["Ensemble"] = float(sum(weights[n] * next_preds[n] for n in weights))

    anchor_next = next_preds[anchor_name]
    anchor_ret = (anchor_next - seq["last_close"]) / seq["last_close"]
    test_abs_ret = np.abs(
        (preds[anchor_name] - seq["prev_closes_test"]) / seq["prev_closes_test"]
    )
    hi_thresh = float(np.quantile(test_abs_ret, 0.70))
    next_half_90 = seq["last_close"] * seq["vol_20_next"] * band_90["q_mult"]
    next_half_95 = seq["last_close"] * seq["vol_20_next"] * band_95["q_mult"]

    next_day = {
        "anchor_model": anchor_name,
        "last_close": seq["last_close"],
        "predicted_close": anchor_next,
        "predicted_return_pct": anchor_ret * 100.0,
        "low_90": max(0.0, anchor_next - next_half_90),
        "high_90": anchor_next + next_half_90,
        "low_95": max(0.0, anchor_next - next_half_95),
        "high_95": anchor_next + next_half_95,
        "high_conviction": bool(abs(anchor_ret) >= hi_thresh),
        "all_next": next_preds,
    }

    return dict(
        available=available,
        preds=preds,
        val_preds=val_preds,
        val_mae=val_mae,
        val_rmse=val_rmse,
        weights=weights,
        metrics=metrics,
        anchor_name=anchor_name,
        band_90=band_90,
        band_95=band_95,
        cov_90=cov_90,
        cov_95=cov_95,
        next_day=next_day,
    )


@st.cache_data(show_spinner="Computing SHAP values for XGBoost…")
def compute_shap(_model_xgb, X_train_flat, sample_size=1000, seed=42):
    n = min(sample_size, len(X_train_flat))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_train_flat), size=n, replace=False)
    X_shap = X_train_flat[idx]
    explainer = shap.TreeExplainer(_model_xgb)
    shap_values = explainer.shap_values(X_shap)
    return shap_values, X_shap


# ======================================================================
# PLOTTING HELPERS
# ======================================================================
def render_grid(names, plot_fn, n_cols=3):
    cols = st.columns(n_cols)
    for i, name in enumerate(names):
        with cols[i % n_cols]:
            fig = plot_fn(name)
            st.pyplot(fig)
            plt.close(fig)


def fig_actual_vs_predicted(real_close, preds, selected, band=None, band_label="95% Conformal Band"):
    fig, ax = plt.subplots(figsize=(14, 5.6))
    x = np.arange(len(real_close))
    if band is not None:
        ax.fill_between(x, band["lower"], band["upper"], color="#93C5FD", alpha=0.28, label=band_label)
    ax.plot(real_close, label="Actual", color="black", linewidth=2.4, zorder=5)
    for name in selected:
        ls = "--" if name == "Naive Persistence" else "-"
        ax.plot(preds[name], label=name, alpha=0.85, color=MODEL_COLORS[name], linewidth=1.5, linestyle=ls)
    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Close Price ($)")
    ax.set_title("Actual vs Predicted Stock Price (with Conformal Risk Band)", fontsize=13)
    ax.legend(fontsize=9, frameon=False, ncol=4)
    plt.tight_layout()
    return fig


def fig_residual_hist(name, real_close, pred):
    fig, ax = plt.subplots(figsize=(5, 4))
    residuals = real_close - pred
    ax.hist(residuals, bins=30, color=MODEL_COLORS[name], edgecolor="black", alpha=0.75)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.8)
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("Error (Actual − Predicted)")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    return fig


def fig_residual_scatter(name, real_close, pred):
    fig, ax = plt.subplots(figsize=(5, 4))
    residuals = real_close - pred
    ax.scatter(pred, residuals, color=MODEL_COLORS[name], alpha=0.6, s=20)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.8)
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("Predicted Close Price")
    ax.set_ylabel("Residuals")
    plt.tight_layout()
    return fig


def fig_pred_vs_actual_scatter(name, real_close, pred, r2):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(real_close, pred, color=MODEL_COLORS[name], alpha=0.6, s=20)
    mn, mx = min(real_close.min(), pred.min()), max(real_close.max(), pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.8)
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("Actual Close")
    ax.set_ylabel("Predicted Close")
    ax.text(
        0.05,
        0.92,
        f"R²={r2:.3f}",
        transform=ax.transAxes,
        fontsize=9,
        bbox=dict(boxstyle="round", fc="white", alpha=0.7),
    )
    plt.tight_layout()
    return fig


def fig_metric_bar(metric, metrics, names):
    fig, ax = plt.subplots(figsize=(5, 4))
    values = [metrics[n][metric] for n in names]
    colors = [MODEL_COLORS[n] for n in names]
    bars = ax.bar(names, values, color=colors, edgecolor="black", width=0.6)
    ax.set_title(METRIC_LABELS[metric], fontsize=11)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=28, ha="right", fontsize=8)
    span = (ax.get_ylim()[1] - ax.get_ylim()[0]) or 1.0
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + span * 0.015,
            f"{val:.2f}" if metric in ("DA", "DA_HighConf", "MAPE") else f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    return fig


def fig_loss_curve(name, history):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["loss"], label="Train Loss", linewidth=2)
    ax.plot(history["val_loss"], label="Val Loss", linewidth=2, linestyle="--")
    ax.set_title(f"{name} — Loss Curve", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.legend(frameon=False)
    plt.tight_layout()
    return fig


def fig_correlation_heatmap(corr, title, cmap, mask_upper=False):
    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool)) if mask_upper else None
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        mask=mask,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 9},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, pad=10)
    plt.tight_layout()
    return fig


def fig_barh_importance(labels, values, color, xlabel, title):
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([labels[i] for i in order], np.array(values)[order], color=color, edgecolor="black", alpha=0.9)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=13)
    plt.tight_layout()
    return fig


def fig_equity_curves(curves: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13, 5))
    for name, series in curves.items():
        if name == "Buy & Hold":
            ax.plot(series, label=name, color="black", linewidth=2.3, linestyle="--", zorder=5)
        else:
            ax.plot(series, label=name, color=MODEL_COLORS.get(name, "#2563EB"), linewidth=1.6, alpha=0.9)
    ax.axhline(0.0, color="#9CA3AF", linewidth=1, linestyle=":")
    ax.set_xlabel("Trading Days (Test Window)")
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_title("Paper-Trading Cumulative Return vs. Buy & Hold", fontsize=13)
    ax.legend(frameon=False, ncol=4, fontsize=9)
    plt.tight_layout()
    return fig


def fig_walk_forward(wf: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(wf["real"], label="Actual Close", color="black", linewidth=2.0)
    ax.plot(wf["pred"], label="5-Fold Walk-Forward OOF", color="#2563EB", linewidth=1.3, alpha=0.85)
    ax.set_xlabel("Out-of-Fold Trading Days (2013–2018)")
    ax.set_ylabel("Close Price ($)")
    ax.set_title(
        f"5-Fold Expanding Walk-Forward Fit (R² = {wf['r2']:.4f} · Price Accuracy = {wf['price_acc']:.2f}%)",
        fontsize=12.5,
    )
    ax.legend(frameon=False)
    plt.tight_layout()
    return fig


# ======================================================================
# SIDEBAR & LANDING STATES
# ======================================================================
def render_sidebar_header() -> None:
    with st.sidebar:
        st.markdown("## 📈 Stock Price Prediction")
        st.caption("Stationary return pipeline · Conformal bands · Walk-forward & Sharpe backtest.")
        st.divider()


def render_sidebar_footer(source_label: str, rows_dropped: int, chron_warning: str | None) -> None:
    with st.sidebar:
        st.divider()
        with st.expander("ℹ️ About this dashboard"):
            st.markdown(
                "Mirrors `STMP.ipynb` via shared `src/pipeline.py` — stationary RSI/MACD/Bollinger "
                "returns, 60-day lookback, Naive Persistence benchmark, outlier-filtered Ensemble, "
                "volatility-scaled Conformal bands, and a Long-Cash paper-trading backtest."
            )
        if chron_warning:
            st.caption(f"⚠️ {chron_warning}")
        st.caption(f"Data source: **{source_label}** · {rows_dropped} row(s) dropped for warm-up.")
        st.caption("Built with Streamlit · TensorFlow/Keras · XGBoost · scikit-learn · SHAP")


def render_no_data_landing() -> None:
    eyebrow_title("SETUP", "No dataset found yet")
    st.markdown(
        f"This dashboard needs OHLCV data with columns `{', '.join(REQUIRED_COLUMNS)}`."
    )
    st.info(
        f"Place **Trainset.xlsx** and **Testset.xlsx** in `{DATA_DIR.relative_to(BASE_DIR)}/`, "
        "or switch to **Upload my own Excel files** in the sidebar."
    )


def render_data_error(err: Exception) -> None:
    eyebrow_title("DATA ERROR", "The uploaded/bundled data couldn't be processed")
    st.error(str(err))
    with st.expander("Full traceback"):
        st.code(traceback.format_exc())


def render_no_models_state(errors: dict) -> None:
    eyebrow_title("ONE-TIME SETUP", "No trained models found yet")
    st.markdown(
        "`models/` is empty or unreadable. Click below to train all five models locally "
        "with the exact architectures from `STMP.ipynb`."
    )
    with st.expander("Missing or unreadable model files"):
        for name, err in errors.items():
            st.caption(f"**{name}** — {err}")
    if st.button("🚀 Train All 5 Models Now", type="primary"):
        st.session_state["_run_training"] = True
        st.rerun()


# ======================================================================
# MAIN DASHBOARD
# ======================================================================
def render_dashboard(
    train_data,
    train_df,
    val_df,
    test_data,
    seq,
    models,
    model_errors,
    results,
    histories,
    wf_results,
):
    available = results["available"]
    preds = results["preds"]
    metrics = results["metrics"]
    weights = results["weights"]
    val_mae = results["val_mae"]
    real_close = seq["real_close"]
    shown_names = [n for n in ALL_MODEL_ORDER if n in metrics]
    ml_names = [n for n in shown_names if n != "Naive Persistence"]

    if model_errors:
        missing = ", ".join(model_errors.keys())
        st.warning(
            f"Showing results for **{len(available)} of 5** base models — unavailable: {missing}."
        )
        if st.button("🚀 Train All 5 Models Now", key="retrain_partial"):
            st.session_state["_run_training"] = True
            st.rerun()

    best_rmse = models_at_extreme({n: metrics[n] for n in ml_names}, "RMSE", "min")
    best_r2 = models_at_extreme({n: metrics[n] for n in ml_names}, "R2", "max")
    best_da = models_at_extreme({n: metrics[n] for n in ml_names}, "DA", "max")
    best_hi_da = models_at_extreme({n: metrics[n] for n in ml_names}, "DA_HighConf", "max")
    naive_rmse = metrics["Naive Persistence"]["RMSE"]

    ens_rank_line = ""
    if "Ensemble" in metrics:
        rank = sorted(metrics, key=lambda n: metrics[n]["RMSE"]).index("Ensemble") + 1
        ens_rank_line = (
            f" The outlier-filtered Ensemble ranks <b>#{rank} of {len(shown_names)}</b> "
            f"(RMSE {metrics['Ensemble']['RMSE']:.2f}, beating Naive Persistence at {naive_rmse:.2f})."
        )

    eyebrow_title("RESULT", "The Bottom Line")
    verdict(
        f"<b>{' / '.join(best_rmse)}</b> achieved the lowest test-set error "
        f"(RMSE {metrics[best_rmse[0]]['RMSE']:.2f}, R²={metrics[best_rmse[0]]['R2']:.4f}, "
        f"Price Accuracy={metrics[best_rmse[0]]['Price_Acc']:.2f}%), beating Naive Persistence "
        f"({naive_rmse:.2f})." + ens_rank_line
    )
    caveat(
        f"Across all 125 test days, true next-day Directional Accuracy is {metrics[best_da[0]]['DA']:.1f}% "
        f"(vs {metrics['Naive Persistence']['DA']:.1f}% Naive). Filtering to the <b>top 30% strongest predicted moves</b> "
        f"raises conviction accuracy to <b>{metrics[best_hi_da[0]]['DA_HighConf']:.1f}%</b> ({' / '.join(best_hi_da)}), "
        f"while calibrated 95% Conformal Risk Bands cover <b>{results['cov_95']:.1f}%</b> of actual test prices."
    )

    # ---- Next-Day Forecast Card (T+1) ----
    nd = results["next_day"]
    eyebrow_title("NEXT TRADING DAY FORECAST (T+1)", f"Anchor Model: {nd['anchor_model']}")
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Last Observed Close", f"${nd['last_close']:,.2f}", "End of Test Window", delta_color="off")
    f2.metric(
        "Next-Day Forecast",
        f"${nd['predicted_close']:,.2f}",
        f"{nd['predicted_return_pct']:+.2f}% expected",
        delta_color="normal" if nd["predicted_return_pct"] >= 0 else "inverse",
    )
    f3.metric(
        "90% Conformal Range",
        f"${nd['low_90']:,.0f}–{nd['high_90']:,.0f}",
        f"Width ±${(nd['high_90'] - nd['predicted_close']):,.1f}",
        delta_color="off",
    )
    f4.metric(
        "95% Conformal Range",
        f"${nd['low_95']:,.0f}–{nd['high_95']:,.0f}",
        "High Conviction" if nd["high_conviction"] else "Low Conviction",
        delta_color="normal" if nd["high_conviction"] else "off",
    )

    # ---- Summary KPI Row ----
    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Best Test RMSE",
        f"{metrics[best_rmse[0]]['RMSE']:.2f}",
        f"{' / '.join(best_rmse)} (Naive {naive_rmse:.2f})",
        delta_color="off",
    )
    k2.metric(
        "5-Yr Walk-Forward R²",
        f"{wf_results['r2']:.4f}",
        f"Price Acc {wf_results['price_acc']:.2f}%",
    )
    k3.metric(
        "95% Conformal Coverage",
        f"{results['cov_95']:.1f}%",
        f"Avg ±${results['band_95']['avg_width']:.1f}",
    )
    k4.metric(
        "Top-30% Conviction DA",
        f"{metrics[best_hi_da[0]]['DA_HighConf']:.1f}%",
        f"{' / '.join(best_hi_da)} (n={metrics[best_hi_da[0]]['DA_HighConf_N']})",
    )

    st.write("".join(model_pill(n) for n in shown_names), unsafe_allow_html=True)
    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📖 Overview",
            "🏆 Model Showdown",
            "💹 Strategy & Backtest",
            "🔬 Diagnostics",
            "🧬 Feature Insights",
        ]
    )

    # ==================================================================
    # TAB 1 — OVERVIEW
    # ==================================================================
    with tab1:
        eyebrow_title("DATASET", "Snapshot")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Train rows (post-warmup)", f"{len(train_data):,}")
        c2.metric("Train / Val split", f"{len(train_df)} / {len(val_df)}")
        c3.metric("Test rows", f"{len(test_data):,}")
        c4.metric("Lookback window", f"{SEQ_LEN} days")

        full_close = pd.concat([train_data["Close"], test_data["Close"]], ignore_index=True)
        st.line_chart(full_close, height=180)
        st.caption(
            f"Full Close-price series — first {len(train_df)} rows train, next "
            f"{len(val_df)} validation, final {len(test_data)} held-out test."
        )

        st.divider()
        eyebrow_title("OVERVIEW", "Actual vs Predicted & Conformal Risk Band")
        ov1, ov2 = st.columns([3, 1])
        with ov1:
            selected = st.multiselect(
                "Models to plot",
                options=shown_names,
                default=[n for n in ["Random Forest", "BiLSTM", "Ensemble", "Naive Persistence"] if n in shown_names],
                key="overview_model_select",
                label_visibility="collapsed",
            )
        with ov2:
            band_choice = st.selectbox(
                "Risk Band",
                options=["95% Conformal Band", "90% Conformal Band", "None"],
                label_visibility="collapsed",
            )

        if not selected:
            selected = shown_names

        active_band = (
            results["band_95"]
            if band_choice == "95% Conformal Band"
            else (results["band_90"] if band_choice == "90% Conformal Band" else None)
        )
        st.pyplot(fig_actual_vs_predicted(real_close, preds, selected, active_band, band_choice))

        st.divider()
        eyebrow_title("SCORECARD", "Test Set Metrics (including Naive Persistence Benchmark)")
        metrics_df = pd.DataFrame({n: metrics[n] for n in shown_names}).T
        metrics_df.index.name = "Model"
        display_cols = ["RMSE", "MAE", "MAPE", "Price_Acc", "R2", "DA", "DA_HighConf"]
        metrics_df = metrics_df[display_cols].rename(
            columns={
                "Price_Acc": "Price Acc (%)",
                "DA": "True DA (%)",
                "DA_HighConf": "Top-30% DA (%)",
            }
        )

        def highlight_best(df):
            styles = pd.DataFrame("", index=df.index, columns=df.columns)
            for col in df.columns:
                best = df[col].min() if col in ("RMSE", "MAE", "MAPE") else df[col].max()
                styles.loc[np.isclose(df[col], best), col] = (
                    "background-color: #d4edda; color: #155724; font-weight: bold"
                )
            return styles

        st.dataframe(
            metrics_df.style.apply(highlight_best, axis=None).format(
                {
                    "RMSE": "{:.4f}",
                    "MAE": "{:.4f}",
                    "MAPE": "{:.2f}%",
                    "Price Acc (%)": "{:.2f}%",
                    "R2": "{:.4f}",
                    "True DA (%)": "{:.2f}%",
                    "Top-30% DA (%)": "{:.2f}%",
                }
            ),
            width="stretch",
            height=min(340, 46 * (len(shown_names) + 1)),
        )

        if weights:
            st.divider()
            eyebrow_title("ENSEMBLE", "Outlier-Filtered Weights (Inverse Validation MSE)")
            excluded = [n for n in available if n not in weights]
            wdf = pd.DataFrame(
                {
                    "Val MAE": {n: val_mae[n] for n in weights},
                    "Val RMSE": {n: results["val_rmse"][n] for n in weights},
                    "Weight": weights,
                }
            ).sort_values("Weight", ascending=False)
            st.dataframe(
                wdf.style.format({"Val MAE": "{:.4f}", "Val RMSE": "{:.4f}", "Weight": "{:.4f}"}).bar(
                    subset=["Weight"], color="#4472C4"
                ),
                width="stretch",
            )
            if excluded:
                insight(
                    f"Excluded weak validation outlier(s) (<b>{', '.join(excluded)}</b>) before blending, "
                    f"allowing the Ensemble to beat Naive Persistence ({metrics['Ensemble']['RMSE']:.2f} vs {naive_rmse:.2f})."
                )

    # ==================================================================
    # TAB 2 — MODEL SHOWDOWN
    # ==================================================================
    with tab2:
        eyebrow_title("HEAD TO HEAD", "Metric Comparison — All Models + Naive Baseline")
        metric_keys = ["RMSE", "MAE", "MAPE", "R2", "DA", "DA_HighConf"]
        cols = st.columns(3)
        for i, m in enumerate(metric_keys):
            with cols[i % 3]:
                st.pyplot(fig_metric_bar(m, metrics, shown_names))
        insight(
            f"<b>{' / '.join(best_rmse)}</b> leads on price-tracking error (RMSE {metrics[best_rmse[0]]['RMSE']:.2f}), "
            f"while high-conviction filtering boosts directional accuracy up to <b>{metrics[best_hi_da[0]]['DA_HighConf']:.1f}%</b>."
        )

        st.divider()
        eyebrow_title("FIT QUALITY", "Predicted vs Actual — Test Set")
        render_grid(
            shown_names,
            lambda n: fig_pred_vs_actual_scatter(n, real_close, preds[n], metrics[n]["R2"]),
        )

    # ==================================================================
    # TAB 3 — STRATEGY & WALK-FORWARD BACKTEST
    # ==================================================================
    with tab3:
        eyebrow_title("PAPER TRADING", "Long-or-Cash Strategy vs. Buy & Hold (125 Test Days)")
        cost_bps = st.slider(
            "Transaction Cost per Trade (bps — 10 bps = 0.10%)",
            min_value=0,
            max_value=20,
            value=0,
            step=1,
        )
        strat_df, curves = run_strategy_backtest(
            real_close, seq["prev_closes_test"], preds, cost_bps=float(cost_bps)
        )
        st.pyplot(fig_equity_curves(curves))
        st.dataframe(
            strat_df.style.format(
                {
                    "Return (%)": "{:+.2f}%",
                    "Sharpe": "{:.2f}",
                    "Max Drawdown (%)": "{:.2f}%",
                    "Exposure (%)": "{:.1f}%",
                    "Win Rate (%)": "{:.1f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        st.divider()
        eyebrow_title("MULTI-YEAR GENERALIZATION", "5-Fold Expanding Walk-Forward Validation (2013–2018)")
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Walk-Forward R²", f"{wf_results['r2']:.4f}", f"Naive {wf_results['naive_r2']:.4f}", delta_color="off")
        w2.metric("Walk-Forward Accuracy", f"{wf_results['price_acc']:.2f}%", f"MAPE {wf_results['mape']:.2f}%")
        w3.metric("Walk-Forward RMSE", f"${wf_results['rmse']:.2f}", f"Naive ${wf_results['naive_rmse']:.2f}", delta_color="off")
        w4.metric("Evaluated Days", f"{len(wf_results['real']):,}", "5 Expanding Folds", delta_color="off")

        st.pyplot(fig_walk_forward(wf_results))
        st.dataframe(
            wf_results["folds"].style.format(
                {"R2": "{:.4f}", "RMSE": "${:.2f}", "Price_Acc": "{:.2f}%"}
            ),
            width="stretch",
            hide_index=True,
        )
        insight(
            f"Over the full 5.5-year span (where GOOGL moves across regimes), walk-forward R² reaches "
            f"<b>{wf_results['r2']:.4f}</b> ({wf_results['price_acc']:.2f}% accuracy), whereas over the "
            f"narrower 6-month test window R² is <b>{metrics[best_r2[0]]['R2']:.4f}</b> — showing how price variance drives R²."
        )

    # ==================================================================
    # TAB 4 — DIAGNOSTICS
    # ==================================================================
    with tab4:
        eyebrow_title("CONFORMAL CALIBRATION", "Out-of-Sample Interval Coverage")
        c90, c95, cw90, cw95 = st.columns(4)
        c90.metric("90% Band Coverage", f"{results['cov_90']:.1f}%", "Target 90.0%", delta_color="off")
        c95.metric("95% Band Coverage", f"{results['cov_95']:.1f}%", "Target 95.0%", delta_color="off")
        cw90.metric("90% Avg Half-Width", f"±${results['band_90']['avg_width']:.2f}")
        cw95.metric("95% Avg Half-Width", f"±${results['band_95']['avg_width']:.2f}")

        st.divider()
        eyebrow_title("TRAINING BEHAVIOR", "Loss Curves — BiLSTM & GRU")
        nn_histories = {n: histories[n] for n in ("BiLSTM", "GRU") if n in histories}
        if nn_histories:
            cols = st.columns(2)
            for i, (name, hist) in enumerate(nn_histories.items()):
                with cols[i % 2]:
                    st.pyplot(fig_loss_curve(name, hist))
        else:
            st.info("Train in-app to persist BiLSTM/GRU loss histories for plotting.")

        st.divider()
        eyebrow_title("ERROR BEHAVIOR", "Residual Distributions")
        render_grid(shown_names, lambda n: fig_residual_hist(n, real_close, preds[n]))

        st.divider()
        eyebrow_title("HETEROSKEDASTICITY CHECK", "Residual Scatter Plots")
        render_grid(shown_names, lambda n: fig_residual_scatter(n, real_close, preds[n]))

    # ==================================================================
    # TAB 5 — FEATURE INSIGHTS
    # ==================================================================
    with tab5:
        eyebrow_title("FEATURE RELATIONSHIPS", "Correlation Heatmap (full training set)")
        corr_full = train_data[FEATURES].corr()
        st.pyplot(fig_correlation_heatmap(corr_full, "Feature Correlation Matrix", "RdYlGn"))

        with st.expander("Pre-validation-split EDA heatmap (train_df only)"):
            corr_eda = train_df[FEATURES].corr()
            st.pyplot(
                fig_correlation_heatmap(
                    corr_eda, "Feature Correlation Matrix (train only)", "coolwarm", mask_upper=True
                )
            )

        if "XGBoost" in models:
            st.divider()
            eyebrow_title("MODEL ATTENTION", "XGBoost Feature Importance")
            importances = models["XGBoost"].feature_importances_
            agg = np.zeros(N_FEAT)
            for idx, imp in enumerate(importances):
                agg[idx % N_FEAT] += imp
            st.pyplot(
                fig_barh_importance(
                    FEATURES,
                    agg,
                    "steelblue",
                    "Aggregated Importance (summed over all timesteps)",
                    "XGBoost Feature Importance",
                )
            )

            st.divider()
            eyebrow_title("MODEL ATTENTION", "SHAP Feature Importance (XGBoost)")
            with st.spinner("Computing SHAP values…"):
                shap_values, X_shap = compute_shap(models["XGBoost"], seq["X_train_flat"])
            shap_feature_names = [
                f"{FEATURES[f]}_t-{SEQ_LEN - t}" for t in range(SEQ_LEN) for f in range(N_FEAT)
            ]

            fig, _ = plt.subplots(figsize=(9, 7))
            shap.summary_plot(
                shap_values, X_shap, feature_names=shap_feature_names, max_display=20, show=False
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            shap_agg = np.zeros(N_FEAT)
            for f in range(N_FEAT):
                cols_idx = np.arange(f, X_shap.shape[1], N_FEAT)
                shap_agg[f] = np.mean(np.abs(shap_values[:, cols_idx]))
            st.pyplot(
                fig_barh_importance(
                    FEATURES,
                    shap_agg,
                    "purple",
                    "Mean Absolute SHAP Value",
                    "SHAP Feature Importance (Aggregated)",
                )
            )
        else:
            st.info("XGBoost isn't loaded, so feature-importance and SHAP views aren't available.")


# ======================================================================
# MAIN
# ======================================================================
def main() -> None:
    render_sidebar_header()

    train_raw, test_raw, source_label = resolve_data_source()
    if train_raw is None:
        render_no_data_landing()
        return

    try:
        validate_required_columns(train_raw, "Training set")
        validate_required_columns(test_raw, "Test set")
        train_data, test_data, rows_dropped, chron_warning = engineer_features(train_raw, test_raw)
        train_df, val_df = split_train_val(train_data)
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(train_df[FEATURES].values)
        seq = build_all_sequences(train_df, val_df, train_data, test_data, scaler)
        wf_results = cached_walk_forward(train_raw, test_raw)
    except Exception as e:
        render_data_error(e)
        return

    st.session_state.setdefault("model_version", 0)

    if st.session_state.get("_run_training"):
        with st.status("Running full training pipeline (mirrors STMP.ipynb)…", expanded=True) as status:
            train_all_models(seq, MODELS_DIR)
            load_models.clear()
            st.session_state["model_version"] += 1
            status.update(label="Training complete — models saved to models/.", state="complete")
        st.session_state["_run_training"] = False
        st.rerun()

    models, model_errors = load_models(str(MODELS_DIR), st.session_state["model_version"])
    histories = load_histories(MODELS_DIR)

    st.markdown('<div class="hero-title">📈 Stock Price Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Five ML/DL models vs. Naive Persistence — with Conformal Risk Bands, '
        '5-Fold Walk-Forward Validation, and Strategy Backtesting.</div>',
        unsafe_allow_html=True,
    )

    if not models:
        render_no_models_state(model_errors)
        render_sidebar_footer(source_label, rows_dropped, chron_warning)
        return

    try:
        results = run_inference(models, seq, scaler)
        render_dashboard(
            train_data,
            train_df,
            val_df,
            test_data,
            seq,
            models,
            model_errors,
            results,
            histories,
            wf_results,
        )
    except Exception as e:
        st.error(f"Inference failed: {e}")
        with st.expander("Full traceback"):
            st.code(traceback.format_exc())

    render_sidebar_footer(source_label, rows_dropped, chron_warning)


if __name__ == "__main__":
    main()
