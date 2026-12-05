"""Shared setup and helpers for the black-carbon proxy notebooks.

The supplied CSV is already cleaned. The starter's mixed-date parser and
repeated-UFP-block cleaner are intentionally not used here: the date column is
ISO-8601 and the copied UFP blocks have already been fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Report-2-BlackCarbon-proxy-data-clean.csv"

TARGET = "BC"
FEATURES = [
    "UFP",
    "PM10",
    "PM2.5",
    "PM1",
    "NO",
    "NO2",
    "NOx",
    "O3",
    "SO2",
    "CO",
    "T",
    "RH",
]
TIME_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
ALL_FEATURES = FEATURES + TIME_FEATURES


def add_time_features(d: pd.DataFrame) -> pd.DataFrame:
    """Add sine/cosine hour-of-day and day-of-week features."""
    d = d.copy()
    hour = d.index.hour + d.index.minute / 60
    dow = d.index.dayofweek
    d["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    d["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    d["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return d


def add_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Mark continuous hourly blocks; gaps start a new segment."""
    df = df.copy()
    df["segment"] = (df.index.to_series().diff() != pd.Timedelta("1h")).cumsum()
    return df


@dataclass
class DataBundle:
    df: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    dev: pd.DataFrame
    features: list[str]
    time_features: list[str]
    all_features: list[str]
    target_name: str
    use_log_target: bool
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    X_dev: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    y_dev: np.ndarray
    Xs_train: np.ndarray
    Xs_val: np.ndarray
    Xs_test: np.ndarray
    scaler: StandardScaler
    tscv: TimeSeriesSplit

    def target(self, d: pd.DataFrame) -> np.ndarray:
        """Target in the space used for training (log or raw)."""
        y = d[self.target_name].to_numpy()
        return np.log(np.clip(y, 1e-3, None)) if self.use_log_target else y

    def to_bc(self, y) -> np.ndarray:
        """Back-transform predictions to BC units."""
        y = np.asarray(y)
        return np.exp(y) if self.use_log_target else y

    def split_summary(self) -> pd.DataFrame:
        rows = []
        for name, part in (("train", self.train), ("validation", self.val), ("test", self.test)):
            rows.append(
                {
                    "split": name,
                    "start": part.index.min(),
                    "end": part.index.max(),
                    "rows": len(part),
                }
            )
        return pd.DataFrame(rows)


@dataclass
class Results:
    bundle: DataBundle
    rows: list[dict] = field(default_factory=list)

    def add(
        self,
        name: str,
        y_true_t,
        y_pred_t,
        split: str = "val",
        train_time: float | None = None,
        notes: str = "",
    ) -> dict:
        yt = self.bundle.to_bc(np.asarray(y_true_t))
        yp = self.bundle.to_bc(np.asarray(y_pred_t))
        row = {
            "model": name,
            "split": split,
            "RMSE": np.sqrt(mean_squared_error(yt, yp)),
            "MAE": mean_absolute_error(yt, yp),
            "R2": r2_score(yt, yp),
            "train_time_s": train_time,
            "notes": notes,
        }
        self.rows.append(row)
        return row

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows).round(4)


def make_evaluator(bundle: DataBundle):
    """Return evaluate(), results_table() and the underlying Results object."""
    results = Results(bundle)

    def evaluate(name, y_true_t, y_pred_t, split="val", train_time=None, notes=""):
        return results.add(
            name,
            y_true_t,
            y_pred_t,
            split=split,
            train_time=train_time,
            notes=notes,
        )

    def results_table():
        return results.table()

    return evaluate, results_table, results


def prepare(use_log_target: bool = True) -> DataBundle:
    """Load the clean CSV, build features, split chronologically, and scale."""
    raw = pd.read_csv(DATA_PATH, sep=";")
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").set_index("date")
    assert not df.index.duplicated().any(), "duplicate timestamps found"

    df = df.dropna(subset=[TARGET])
    df[FEATURES] = df[FEATURES].interpolate(method="time", limit=3)
    df = df.dropna(subset=FEATURES)
    df = add_segments(df)
    df = add_time_features(df)

    n = len(df)
    i_train, i_val = int(0.70 * n), int(0.85 * n)
    train, val, test = df.iloc[:i_train], df.iloc[i_train:i_val], df.iloc[i_val:]
    dev = pd.concat([train, val])

    X_train = train[ALL_FEATURES].to_numpy()
    X_val = val[ALL_FEATURES].to_numpy()
    X_test = test[ALL_FEATURES].to_numpy()
    X_dev = dev[ALL_FEATURES].to_numpy()

    def target(d):
        y = d[TARGET].to_numpy()
        return np.log(np.clip(y, 1e-3, None)) if use_log_target else y

    y_train, y_val, y_test, y_dev = target(train), target(val), target(test), target(dev)
    scaler = StandardScaler().fit(X_train)

    return DataBundle(
        df=df,
        train=train,
        val=val,
        test=test,
        dev=dev,
        features=FEATURES,
        time_features=TIME_FEATURES,
        all_features=ALL_FEATURES,
        target_name=TARGET,
        use_log_target=use_log_target,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        X_dev=X_dev,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        y_dev=y_dev,
        Xs_train=scaler.transform(X_train),
        Xs_val=scaler.transform(X_val),
        Xs_test=scaler.transform(X_test),
        scaler=scaler,
        tscv=TimeSeriesSplit(n_splits=5),
    )


def compare_protocols(model, X, y, index, to_bc, n_splits=5, seed=SEED) -> pd.DataFrame:
    """Evaluate the same model under the six validation protocols."""
    weeks = (index - index[0]).days // 7
    spring = index.month <= 6
    protocols = {
        "1. Shuffled K-fold (random)": KFold(
            n_splits, shuffle=True, random_state=seed
        ).split(X),
        "2. Blocked by week K-fold": GroupKFold(n_splits).split(X, y, groups=weeks),
        "3. Contiguous K-fold (no shuffle)": KFold(n_splits, shuffle=False).split(X),
        "4. Forward chaining (TimeSeriesSplit)": TimeSeriesSplit(n_splits).split(X),
        "5. Train Jan-Apr -> test Jul-Oct": [(np.where(spring)[0], np.where(~spring)[0])],
        "6. Train Jul-Oct -> test Jan-Apr": [(np.where(~spring)[0], np.where(spring)[0])],
    }
    rows = []
    for name, splits in protocols.items():
        yt_all, yp_all = [], []
        for tr, te in splits:
            m = clone(model).fit(X[tr], y[tr])
            yt_all.append(y[te])
            yp_all.append(m.predict(X[te]))
        yt = to_bc(np.concatenate(yt_all))
        yp = to_bc(np.concatenate(yp_all))
        rows.append(
            {
                "protocol": name,
                "RMSE": np.sqrt(mean_squared_error(yt, yp)),
                "R2": r2_score(yt, yp),
            }
        )
    return pd.DataFrame(rows).set_index("protocol").round(3)


def gap_summary(df: pd.DataFrame, min_hours: float = 1.0) -> pd.Series:
    """Return gaps longer than *min_hours*, largest first (hours)."""
    gaps = df.index.to_series().diff().dt.total_seconds() / 3600
    return gaps[gaps > min_hours].sort_values(ascending=False)


def nox_fit(df: pd.DataFrame) -> np.ndarray:
    """Least-squares coefficients for NOx ~ 1 + NO2 + NO."""
    X = np.column_stack([np.ones(len(df)), df["NO2"].to_numpy(), df["NO"].to_numpy()])
    return np.linalg.lstsq(X, df["NOx"].to_numpy(), rcond=None)[0]


def repeated_block_mask(series: pd.Series, block: int = 12, max_lag: int = 48) -> np.ndarray:
    """Non-mutating audit for repeated blocks (the clean file should return none)."""
    values = series.to_numpy(dtype=float)
    flagged = np.zeros(len(values), dtype=bool)
    for i in range(len(values) - block):
        for j in range(i + block, min(i + max_lag, len(values) - block + 1)):
            if np.array_equal(values[i : i + block], values[j : j + block]):
                flagged[j : j + block] = True
    return flagged
