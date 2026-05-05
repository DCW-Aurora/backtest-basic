---
title: Backtrader Strategy Lab
colorFrom: green
colorTo: red
sdk: streamlit
sdk_version: 1.57.0
app_file: dashboard.py
pinned: false
license: gpl-3.0
---

# Backtrader Strategy Lab

A public-ready Streamlit dashboard for experimenting with Backtrader strategies.

The app provides a white-background institutional research interface with:

- Double MA, RSI, and MACD strategy menus
- Add/reduce scaling rules
- Yahoo-style CSV upload
- Optional adjusted-price handling
- Candlestick, equity, and drawdown charts
- Order blotter, closed trade ledger, and run configuration views
- US-style and China-style market color conventions

This is a research tool only. It is not investment advice and does not place live trades.

## Local Run

Single-stock Version1:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

Multi-stock Version2:

```powershell
python -m streamlit run dashboard_v2.py
```

## CSV Format

Uploaded files should use Yahoo-style columns:

```text
Date,Open,High,Low,Close,Adj Close,Volume
```

`Adj Close` is optional. When it exists, the app can adjust OHLC by `Adj Close / Close`.

Version2 accepts one combined CSV with up to 50 tickers:

```text
ticker,date,open,high,low,close,adj_close,volume
```

## Hugging Face Spaces

Create a Streamlit Space, upload this folder, and set the app entrypoint to:

```text
dashboard.py
```

Free hosting can be slower for very large CSV uploads. The app processes uploads in memory and does not intentionally persist uploaded files to disk.
