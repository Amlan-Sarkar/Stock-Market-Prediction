"""Shared pipeline for Stock Market Price Prediction (stationary returns, conformal bands, walk-forward & backtest)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import TimeSeriesSplit

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

FEATURES = [
    "Open_ret",
    "High_ret",
    "Low_ret",
    "Close_ret",
    "Volume_log",
    "RSI",
    "MACD_norm",
    "MACD_Signal_norm",
    "BB_PctB",
]
TARGET_COL = FEATURES.index("Close_ret")
SEQ_LEN = 60
N_FEAT = len(FEATURES)

NN_FEATURES = ["Close_ret", "Volume_log", "RSI", "MACD_norm", "MACD_Signal_norm"]
NN_INDICES = [FEATURES.index(f) for f in NN_FEATURES]
N_FEAT_NN = len(NN_FEATURES)

TRAIN_VAL_SPLIT = 0.8

BASE_MODEL_ORDER = ["BiLSTM", "GRU", "XGBoost", "Linear Regression", "Random Forest"]
ALL_MODEL_ORDER = BASE_MODEL_ORDER + ["Ensemble", "Naive Persistence"]


def validate_required_columns(df: pd.DataFrame, label: str) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"**{label}** is missing required column(s): {missing}")


def chronology_warning(combined: pd.DataFrame) -> str | None:
    if "Date" not in combined.columns:
        return (
            "No 'Date' column found in the data — chronological ordering of "
            "train -> test is assumed, not verified."
        )
    dates = pd.to_datetime(combined["Date"])
    if not dates.is_monotonic_increasing:
        return (
            "Dates are not sorted ascending — the indicator/lookback logic assumes "
            "the training set is immediately followed by the test set in time."
        )
    return None


def engineer_features_pure(
    train_data: pd.DataFrame, test_data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, int, str | None]:
    """Compute causal stationary return/indicator features and rolling 20-day volatility."""
    train_len = len(train_data)
    combined_len = train_len + len(test_data)
    combined = pd.concat([train_data, test_data], axis=0).reset_index(drop=True)

    chron_warning = chronology_warning(combined)

    delta = combined["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-10)
    combined["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    ema12 = combined["Close"].ewm(span=12, adjust=False).mean()
    ema26 = combined["Close"].ewm(span=26, adjust=False).mean()
    combined["MACD"] = ema12 - ema26
    combined["MACD_Signal"] = combined["MACD"].ewm(span=9, adjust=False).mean()

    rolling_mean = combined["Close"].rolling(20).mean()
    rolling_std = combined["Close"].rolling(20).std()
    combined["BB_Upper"] = rolling_mean + 2.0 * rolling_std
    combined["BB_Lower"] = rolling_mean - 2.0 * rolling_std

    prev_close = combined["Close"].shift(1)
    combined["Open_ret"] = (combined["Open"] - prev_close) / prev_close
    combined["High_ret"] = (combined["High"] - prev_close) / prev_close
    combined["Low_ret"] = (combined["Low"] - prev_close) / prev_close
    combined["Close_ret"] = (combined["Close"] - prev_close) / prev_close
    combined["Volume_log"] = np.log1p(combined["Volume"])
    combined["MACD_norm"] = combined["MACD"] / combined["Close"]
    combined["MACD_Signal_norm"] = combined["MACD_Signal"] / combined["Close"]

    bb_width = (combined["BB_Upper"] - combined["BB_Lower"]).replace(0, 1e-10)
    combined["BB_PctB"] = (combined["Close"] - combined["BB_Lower"]) / bb_width

    # Causal prior-day rolling 20-day return volatility for conformal band scaling
    combined["Vol_20"] = combined["Close_ret"].rolling(20).std().shift(1)

    combined.dropna(inplace=True)
    combined.reset_index(drop=True, inplace=True)

    rows_dropped = combined_len - len(combined)
    new_train_len = train_len - rows_dropped
    if new_train_len <= SEQ_LEN + 10:
        raise ValueError(
            "After dropping indicator warm-up rows, too little training data remains "
            f"({new_train_len} rows) to build {SEQ_LEN}-day sequences. Provide a longer "
            "training series."
        )

    train_out = combined.iloc[:new_train_len].reset_index(drop=True)
    test_out = combined.iloc[new_train_len:].reset_index(drop=True)
    return train_out, test_out, rows_dropped, chron_warning


def split_train_val(train_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(TRAIN_VAL_SPLIT * len(train_data))
    train_df = train_data.iloc[:split_idx].reset_index(drop=True)
    val_df = train_data.iloc[split_idx:].reset_index(drop=True)
    return train_df, val_df


def build_sequences(data: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len : i])
        y.append(data[i, TARGET_COL])
    return np.array(X), np.array(y)


def build_raw_targets(series: np.ndarray, seq_len: int) -> np.ndarray:
    return np.asarray(series)[seq_len:]


def inverse_return(scaled_preds: np.ndarray, scaler) -> np.ndarray:
    dummy = np.zeros((len(scaled_preds), N_FEAT))
    dummy[:, TARGET_COL] = scaled_preds
    return scaler.inverse_transform(dummy)[:, TARGET_COL]


def predict_returns(model, X: np.ndarray, scaler) -> np.ndarray:
    raw = model.predict(X, verbose=0).flatten()
    return inverse_return(raw, scaler)


def reconstruct_from_returns(pred_returns: np.ndarray, prev_closes: np.ndarray) -> np.ndarray:
    return prev_closes * (1.0 + pred_returns)


def directional_accuracy_vs_prev(
    real: np.ndarray, pred: np.ndarray, prev_closes: np.ndarray
) -> float:
    """True next-day directional accuracy relative to prior day's actual close."""
    real_dir = real > prev_closes
    pred_dir = pred > prev_closes
    return float(np.mean(real_dir == pred_dir) * 100.0)


def confidence_directional_accuracy(
    real: np.ndarray,
    pred: np.ndarray,
    prev_closes: np.ndarray,
    top_quantile: float = 0.70,
) -> tuple[float, int]:
    """Directional accuracy restricted to the top-(1-top_quantile) strongest predicted moves."""
    pred_ret = (pred - prev_closes) / np.where(prev_closes != 0, prev_closes, np.nan)
    abs_ret = np.abs(pred_ret)
    if np.allclose(abs_ret, 0.0):
        return directional_accuracy_vs_prev(real, pred, prev_closes), len(real)
    thresh = float(np.quantile(abs_ret, top_quantile))
    mask = abs_ret >= thresh
    if int(mask.sum()) == 0:
        return directional_accuracy_vs_prev(real, pred, prev_closes), len(real)
    real_dir = real[mask] > prev_closes[mask]
    pred_dir = pred[mask] > prev_closes[mask]
    return float(np.mean(real_dir == pred_dir) * 100.0), int(mask.sum())


def compute_regression_metrics(
    real: np.ndarray, pred: np.ndarray, prev_closes: np.ndarray
) -> dict:
    rmse = float(np.sqrt(mean_squared_error(real, pred)))
    mae = float(mean_absolute_error(real, pred))
    mape = float(
        np.mean(np.abs((real - pred) / np.where(real != 0, real, np.nan))) * 100.0
    )
    price_acc = float(100.0 - mape)
    r2 = float(r2_score(real, pred))
    evs = float(explained_variance_score(real, pred))
    da = directional_accuracy_vs_prev(real, pred, prev_closes)
    da_hi, da_hi_n = confidence_directional_accuracy(real, pred, prev_closes, 0.70)
    return dict(
        RMSE=rmse,
        MAE=mae,
        MAPE=mape,
        Price_Acc=price_acc,
        R2=r2,
        EVS=evs,
        DA=da,
        DA_HighConf=da_hi,
        DA_HighConf_N=da_hi_n,
    )


def build_all_sequences(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    scaler,
) -> dict:
    train_scaled = scaler.transform(train_df[FEATURES].values)
    X_train, y_train = build_sequences(train_scaled, SEQ_LEN)
    X_train_nn = X_train[:, :, NN_INDICES]
    y_train_ret = build_raw_targets(train_df["Close_ret"].values, SEQ_LEN)
    X_train_flat = X_train.reshape(len(X_train), -1)

    val_inputs = pd.concat(
        (train_df[FEATURES].tail(SEQ_LEN), val_df[FEATURES]), axis=0
    ).reset_index(drop=True)
    val_scaled_full = scaler.transform(val_inputs.values)
    X_val, y_val = build_sequences(val_scaled_full, SEQ_LEN)
    X_val_nn = X_val[:, :, NN_INDICES]
    y_val_ret = build_raw_targets(val_inputs["Close_ret"].values, SEQ_LEN)
    X_val_flat = X_val.reshape(len(X_val), -1)

    dataset_total = pd.concat(
        (train_data[FEATURES], test_data[FEATURES]), axis=0
    ).reset_index(drop=True)
    inputs = dataset_total[len(dataset_total) - len(test_data) - SEQ_LEN :].values
    inputs = scaler.transform(inputs)
    X_test, _ = build_sequences(inputs, SEQ_LEN)
    X_test_flat = X_test.reshape(len(X_test), -1)
    X_test_nn = X_test[:, :, NN_INDICES]
    real_close = test_data["Close"].values

    if len(X_test) != len(real_close):
        raise ValueError(
            f"Length mismatch: X_test has {len(X_test)} rows but real_close has "
            f"{len(real_close)} rows. Check test data alignment after indicator computation."
        )

    prev_closes_test = np.concatenate(
        [[train_data["Close"].values[-1]], test_data["Close"].values[:-1]]
    )
    prev_closes_val = np.concatenate(
        [[train_df["Close"].values[-1]], val_df["Close"].values[:-1]]
    )
    val_real = val_df["Close"].values

    # Final 60-day window ending on last test row for T+1 next-day forecast
    X_next = inputs[-SEQ_LEN:].reshape(1, SEQ_LEN, N_FEAT)
    X_next_nn = X_next[:, :, NN_INDICES]
    X_next_flat = X_next.reshape(1, -1)

    vol_20_val = np.maximum(val_df["Vol_20"].values, 1e-4)
    vol_20_test = np.maximum(test_data["Vol_20"].values, 1e-4)
    vol_20_next = float(max(test_data["Close_ret"].tail(20).std(), 1e-4))

    return dict(
        X_train=X_train,
        y_train=y_train,
        X_train_nn=X_train_nn,
        y_train_ret=y_train_ret,
        X_train_flat=X_train_flat,
        X_val=X_val,
        y_val=y_val,
        X_val_nn=X_val_nn,
        y_val_ret=y_val_ret,
        X_val_flat=X_val_flat,
        X_test=X_test,
        X_test_flat=X_test_flat,
        X_test_nn=X_test_nn,
        real_close=real_close,
        prev_closes_test=prev_closes_test,
        prev_closes_val=prev_closes_val,
        val_real=val_real,
        X_next_nn=X_next_nn,
        X_next_flat=X_next_flat,
        last_close=float(test_data["Close"].values[-1]),
        vol_20_val=vol_20_val,
        vol_20_test=vol_20_test,
        vol_20_next=vol_20_next,
    )


def compute_conformal_bands(
    val_real: np.ndarray,
    val_pred: np.ndarray,
    prev_val: np.ndarray,
    vol_val: np.ndarray,
    test_pred: np.ndarray,
    prev_test: np.ndarray,
    vol_test: np.ndarray,
    alpha: float = 0.05,
) -> dict:
    """Volatility-scaled split-conformal prediction bands calibrated on validation residuals."""
    denom_val = prev_val * np.maximum(vol_val, 1e-4)
    norm_res = np.abs(val_real - val_pred) / np.where(denom_val > 0, denom_val, 1.0)
    n = len(norm_res)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    q_mult = float(np.quantile(norm_res, q_level))

    half_band = prev_test * np.maximum(vol_test, 1e-4) * q_mult
    lower = np.maximum(0.0, test_pred - half_band)
    upper = test_pred + half_band
    return {
        "q_mult": q_mult,
        "half_band": half_band,
        "lower": lower,
        "upper": upper,
        "avg_width": float(np.mean(half_band)),
    }


def run_walk_forward_backtest(
    train_raw: pd.DataFrame, test_raw: pd.DataFrame, n_splits: int = 5
) -> dict:
    """5-fold expanding-window TimeSeriesSplit backtest across the full multi-year series."""
    comb = pd.concat([train_raw, test_raw], axis=0).reset_index(drop=True)
    comb["ret"] = comb["Close"].pct_change()
    comb["vol_5"] = comb["ret"].rolling(5).std().shift(1)
    comb["vol_20"] = comb["ret"].rolling(20).std().shift(1)
    comb["hl_range"] = ((comb["High"] - comb["Low"]) / comb["Close"]).shift(1)
    comb["mom_5"] = comb["Close"].pct_change(5).shift(1)
    comb["mom_20"] = comb["Close"].pct_change(20).shift(1)
    comb["v_log"] = np.log1p(comb["Volume"]).shift(1)
    comb["prev_close"] = comb["Close"].shift(1)

    wf_cols = ["vol_5", "vol_20", "hl_range", "mom_5", "mom_20", "v_log"]
    clean = comb.dropna(subset=wf_cols + ["ret", "prev_close"]).reset_index(drop=True)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    wf_real, wf_pred, wf_naive, fold_rows = [], [], [], []
    for fold_idx, (tr_i, va_i) in enumerate(tscv.split(clean), start=1):
        model = RidgeCV(alphas=np.logspace(-1, 5, 25))
        model.fit(clean.iloc[tr_i][wf_cols], clean.iloc[tr_i]["ret"])
        p_ret = model.predict(clean.iloc[va_i][wf_cols])
        p_close = clean.iloc[va_i]["prev_close"].values * (1.0 + p_ret)
        y_true = clean.iloc[va_i]["Close"].values
        y_naive = clean.iloc[va_i]["prev_close"].values

        wf_real.append(y_true)
        wf_pred.append(p_close)
        wf_naive.append(y_naive)

        fold_mape = float(np.mean(np.abs((y_true - p_close) / y_true)) * 100.0)
        fold_rows.append(
            {
                "Fold": f"Fold {fold_idx}",
                "Rows": len(va_i),
                "R2": float(r2_score(y_true, p_close)),
                "RMSE": float(np.sqrt(mean_squared_error(y_true, p_close))),
                "Price_Acc": 100.0 - fold_mape,
            }
        )

    real_all = np.concatenate(wf_real)
    pred_all = np.concatenate(wf_pred)
    naive_all = np.concatenate(wf_naive)
    mape_all = float(np.mean(np.abs((real_all - pred_all) / real_all)) * 100.0)

    return {
        "real": real_all,
        "pred": pred_all,
        "naive": naive_all,
        "r2": float(r2_score(real_all, pred_all)),
        "rmse": float(np.sqrt(mean_squared_error(real_all, pred_all))),
        "mape": mape_all,
        "price_acc": float(100.0 - mape_all),
        "naive_r2": float(r2_score(real_all, naive_all)),
        "naive_rmse": float(np.sqrt(mean_squared_error(real_all, naive_all))),
        "folds": pd.DataFrame(fold_rows),
    }


def run_strategy_backtest(
    real_close: np.ndarray,
    prev_closes: np.ndarray,
    preds: dict[str, np.ndarray],
    cost_bps: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Simulate a Long-or-Cash daily paper-trading strategy vs Buy & Hold."""
    real_ret = (real_close - prev_closes) / np.where(prev_closes != 0, prev_closes, np.nan)
    bh_equity = np.cumprod(1.0 + real_ret)

    def summarize(name: str, strat_ret: np.ndarray, pos: np.ndarray) -> dict:
        eq = np.cumprod(1.0 + strat_ret)
        cum_ret = float(eq[-1] - 1.0)
        std = float(np.std(strat_ret))
        sharpe = float(np.mean(strat_ret) / std * np.sqrt(252.0)) if std > 1e-9 else 0.0
        max_dd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
        exposure = float(np.mean(pos) * 100.0)
        active = pos > 0
        win_rate = float(np.mean(real_ret[active] > 0) * 100.0) if np.any(active) else 0.0
        return {
            "Strategy": name,
            "Return (%)": cum_ret * 100.0,
            "Sharpe": sharpe,
            "Max Drawdown (%)": max_dd * 100.0,
            "Exposure (%)": exposure,
            "Win Rate (%)": win_rate,
        }

    bh_pos = np.ones_like(real_ret)
    rows = [summarize("Buy & Hold", real_ret, bh_pos)]
    curves = {"Buy & Hold": (bh_equity - 1.0) * 100.0}

    fee_rate = cost_bps / 10000.0
    for name, pred in preds.items():
        if name == "Naive Persistence":
            continue
        pos = (pred > prev_closes).astype(float)
        trades = np.abs(np.diff(np.concatenate([[0.0], pos])))
        strat_ret = pos * real_ret - trades * fee_rate
        rows.append(summarize(name, strat_ret, pos))
        curves[name] = (np.cumprod(1.0 + strat_ret) - 1.0) * 100.0

    summary_df = pd.DataFrame(rows).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    return summary_df, curves
