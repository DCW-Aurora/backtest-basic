from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATASETS = {
    "ORCL 1995-2014": ROOT / "datas" / "orcl-1995-2014.txt",
    "NVDA 1999-2014": ROOT / "datas" / "nvda-1999-2014.txt",
    "YHOO 1996-2015": ROOT / "datas" / "yhoo-1996-2015.txt",
}
REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def normalize_price_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", *numeric_cols])
    if df.empty:
        raise ValueError("The CSV has no valid price rows after parsing.")

    df = df.sort_values("date").set_index("date")
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    else:
        df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce").fillna(df["close"])
    return df


def apply_price_adjustment(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    factor = df["adj_close"] / df["close"]
    factor = factor.replace([float("inf"), float("-inf")], pd.NA).fillna(1.0)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col] * factor
    return df


def has_adjusted_close(df: pd.DataFrame) -> bool:
    return "adj_close" in df.columns and not df["adj_close"].equals(df["close"])


def load_bundled_data(path: Path) -> pd.DataFrame:
    return normalize_price_data(pd.read_csv(path))


def load_uploaded_data(file_bytes: bytes) -> pd.DataFrame:
    return normalize_price_data(pd.read_csv(BytesIO(file_bytes)))


def filter_date_range(df: pd.DataFrame, start_date, end_date) -> pd.DataFrame:
    mask = (df.index.date >= start_date) & (df.index.date <= end_date)
    return df.loc[mask].copy()
