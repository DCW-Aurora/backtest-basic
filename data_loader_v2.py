from __future__ import annotations

from io import BytesIO

import pandas as pd


REQUIRED_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume"]
MAX_TICKERS = 50


def normalize_combined_price_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df = df[df["ticker"] != ""]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    else:
        df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce").fillna(df["close"])

    df = df.dropna(subset=["ticker", "date", *numeric_cols])
    if df.empty:
        raise ValueError("The combined CSV has no valid price rows after parsing.")

    tickers = sorted(df["ticker"].unique())
    if len(tickers) > MAX_TICKERS:
        raise ValueError(f"Version2 supports up to {MAX_TICKERS} tickers. Found {len(tickers)}.")

    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_combined_uploaded_data(file_bytes: bytes) -> pd.DataFrame:
    return normalize_combined_price_data(pd.read_csv(BytesIO(file_bytes)))


def has_adjusted_close(df: pd.DataFrame) -> bool:
    return "adj_close" in df.columns and not df["adj_close"].equals(df["close"])


def apply_price_adjustment(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    factor = df["adj_close"] / df["close"]
    factor = factor.replace([float("inf"), float("-inf")], pd.NA).fillna(1.0)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col] * factor
    return df


def split_by_ticker(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    universe = {}
    for ticker, ticker_df in df.groupby("ticker", sort=True):
        cleaned = ticker_df.drop(columns=["ticker"]).copy()
        cleaned = cleaned.sort_values("date").set_index("date")
        if not cleaned.empty:
            universe[str(ticker)] = cleaned

    if not universe:
        raise ValueError("No non-empty ticker groups were found.")
    return universe


def filter_date_range(df: pd.DataFrame, start_date, end_date) -> pd.DataFrame:
    dates = pd.to_datetime(df["date"]).dt.date
    return df.loc[(dates >= start_date) & (dates <= end_date)].copy()


def universe_date_bounds(df: pd.DataFrame):
    dates = pd.to_datetime(df["date"])
    return dates.min().date(), dates.max().date()
