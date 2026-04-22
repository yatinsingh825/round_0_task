# 01_load_and_clean.py
# PURPOSE: Load both datasets, clean them, and save cleaned versions to outputs/

import pandas as pd
import numpy as np
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_FG   = "data/fear_greed_index.csv"
RAW_HIST = "data/historical_data.csv"

OUT_FG   = "outputs/reports/fear_greed_clean.csv"
OUT_HIST = "outputs/reports/historical_trades_clean.csv"

os.makedirs("outputs/reports", exist_ok=True)
os.makedirs("outputs/charts", exist_ok=True)

# ── 1. Load Fear & Greed ───────────────────────────────────────────────────────
print("=" * 60)
print("LOADING FEAR & GREED INDEX")
print("=" * 60)

fg = pd.read_csv(RAW_FG)
print("\nRaw shape:", fg.shape)
print(fg.head())
print("\nDtypes:\n", fg.dtypes)
print("\nNulls:\n", fg.isnull().sum())

# Clean
fg.columns = fg.columns.str.strip().str.lower().str.replace(" ", "_")
print("\nCleaned columns:", fg.columns.tolist())

# Parse date — try both 'date' and 'timestamp' columns
if 'date' in fg.columns:
    fg['date'] = pd.to_datetime(fg['date'], errors='coerce')
elif 'timestamp' in fg.columns:
    fg['date'] = pd.to_datetime(fg['timestamp'], errors='coerce')

fg['classification'] = fg['classification'].str.strip().str.title()  # e.g. "Fear", "Greed"
fg['value'] = pd.to_numeric(fg['value'], errors='coerce')

fg.dropna(subset=['date', 'value', 'classification'], inplace=True)
fg.sort_values('date', inplace=True)
fg.reset_index(drop=True, inplace=True)

print("\nCleaned Fear & Greed shape:", fg.shape)
print(fg['classification'].value_counts())
print(fg.head())

fg.to_csv(OUT_FG, index=False)
print(f"\n✅ Saved cleaned Fear & Greed to: {OUT_FG}")


# ── 2. Load Historical Trades ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("LOADING HISTORICAL TRADES")
print("=" * 60)

ht = pd.read_csv(RAW_HIST)
print("\nRaw shape:", ht.shape)
print(ht.head())
print("\nDtypes:\n", ht.dtypes)
print("\nNulls:\n", ht.isnull().sum())

# Normalize column names
ht.columns = ht.columns.str.strip().str.lower().str.replace(" ", "_")
print("\nCleaned columns:", ht.columns.tolist())

# Parse timestamp — handles both epoch ms/sec and datetime strings
ts_col = 'timestamp'   # fallback
for candidate in ['timestamp_ist', 'timestamp']:
    if candidate in ht.columns:
        ts_col = candidate
        break

print(f"Using timestamp column: '{ts_col}'")

sample_val = ht[ts_col].dropna().iloc[0]
print(f"Sample timestamp value: {sample_val}")

try:
    if str(sample_val).isdigit() and len(str(int(float(sample_val)))) == 13:
        ht['date'] = pd.to_datetime(ht[ts_col], unit='ms', errors='coerce')
    elif str(sample_val).isdigit() and len(str(int(float(sample_val)))) == 10:
        ht['date'] = pd.to_datetime(ht[ts_col], unit='s', errors='coerce')
    else:
        ht['date'] = pd.to_datetime(ht[ts_col], errors='coerce')
except Exception as e:
    print(f"Timestamp parse error: {e}")
    ht['date'] = pd.to_datetime(ht[ts_col], errors='coerce')

ht['date_only'] = ht['date'].dt.normalize()   # date without time → for merging with FG

# Numeric columns
for col in ['execution_price', 'size_tokens', 'size_usd', 'closed_pnl', 'fee']:
    if col in ht.columns:
        ht[col] = pd.to_numeric(ht[col], errors='coerce')

# Side column standardization
if 'side' in ht.columns:
    ht['side'] = ht['side'].str.strip().str.upper()   # BUY / SELL

# Direction column standardization
if 'direction' in ht.columns:
    ht['direction'] = ht['direction'].str.strip().str.title()

ht.dropna(subset=['date', 'account'], inplace=True)
ht.reset_index(drop=True, inplace=True)

print("\nCleaned Historical Trades shape:", ht.shape)
print("\nSide value counts:\n", ht['side'].value_counts() if 'side' in ht.columns else "N/A")
print("\nDate range:", ht['date'].min(), "→", ht['date'].max())
print(ht.head())

ht.to_csv(OUT_HIST, index=False)
print(f"\n✅ Saved cleaned Historical Trades to: {OUT_HIST}")

print("\n🎉 Step 1 Complete. Run 02_eda_sentiment.py next.")