# 04_merge_and_analysis.py
# PURPOSE: Merge trades with Fear & Greed, analyze how sentiment affects trader behavior & performance

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
import os

os.makedirs("outputs/charts", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# ── Load both cleaned datasets ─────────────────────────────────────────────────
fg = pd.read_csv("outputs/reports/fear_greed_clean.csv", parse_dates=['date'])
ht = pd.read_csv("outputs/reports/historical_trades_clean.csv",
                 parse_dates=['date', 'date_only'])

fg['date_only'] = fg['date'].dt.normalize()

# ── Bucket function (consistent with file 2) ───────────────────────────────────
def bucket(val):
    if val <= 24:   return "Extreme Fear"
    elif val <= 44: return "Fear"
    elif val <= 55: return "Neutral"
    elif val <= 74: return "Greed"
    else:           return "Extreme Greed"

fg['bucket'] = fg['value'].apply(bucket)
BUCKET_ORDER  = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
BUCKET_COLORS = {
    "Extreme Fear":  "#d73027",
    "Fear":          "#fc8d59",
    "Neutral":       "#fee08b",
    "Greed":         "#91cf60",
    "Extreme Greed": "#1a9850"
}

# ── MERGE ──────────────────────────────────────────────────────────────────────
fg_slim = fg[['date_only', 'value', 'bucket']].rename(
    columns={'value': 'fg_value', 'bucket': 'fg_bucket'}
)
merged = ht.merge(fg_slim, on='date_only', how='inner')

print("=" * 60)
print("MERGED DATASET")
print("=" * 60)
print(f"Trades before merge : {len(ht)}")
print(f"Trades after merge  : {len(merged)}")
print(f"Date range          : {merged['date_only'].min().date()} → {merged['date_only'].max().date()}")
print(f"\nSentiment bucket distribution in merged data:")
print(merged['fg_bucket'].value_counts())

merged.to_csv("outputs/reports/merged_trades_sentiment.csv", index=False)
print("\n✅ Saved: outputs/reports/merged_trades_sentiment.csv")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 1 — Avg PnL by Sentiment Bucket
# ══════════════════════════════════════════════════════════════════════════════
pnl_by_bucket = merged.groupby('fg_bucket')['closed_pnl'].agg(
    ['mean', 'median', 'sum', 'count', 'std']
).reindex(BUCKET_ORDER)
pnl_by_bucket.columns = ['avg_pnl', 'median_pnl', 'total_pnl', 'trade_count', 'std_pnl']

print("\n📊 PnL by Sentiment Bucket:")
print(pnl_by_bucket.round(2))
pnl_by_bucket.to_csv("outputs/reports/pnl_by_sentiment.csv")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
colors = [BUCKET_COLORS[b] for b in pnl_by_bucket.index]

# Avg PnL
bars = axes[0].bar(pnl_by_bucket.index, pnl_by_bucket['avg_pnl'],
                   color=colors, edgecolor='black', linewidth=0.5)
axes[0].axhline(0, color='black', linewidth=1, linestyle='--')
for bar, val in zip(bars, pnl_by_bucket['avg_pnl']):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + (2 if val >= 0 else -8),
                 f'${val:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
axes[0].set_title("Average Trade PnL by Sentiment", fontweight='bold')
axes[0].set_xlabel("Sentiment Bucket")
axes[0].set_ylabel("Avg Closed PnL (USD)")
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=15)

# Trade count
axes[1].bar(pnl_by_bucket.index, pnl_by_bucket['trade_count'],
            color=colors, edgecolor='black', linewidth=0.5)
axes[1].set_title("Trade Count by Sentiment", fontweight='bold')
axes[1].set_xlabel("Sentiment Bucket")
axes[1].set_ylabel("Number of Trades")
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=15)

plt.tight_layout()
plt.savefig("outputs/charts/13_pnl_by_sentiment.png", dpi=150)
plt.show()
print("✅ Saved: 13_pnl_by_sentiment.png")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 2 — Win Rate by Sentiment Bucket
# ══════════════════════════════════════════════════════════════════════════════
def win_rate(x):
    wins = (x > 0).sum()
    total = (x != 0).sum()
    return (wins / total * 100) if total > 0 else np.nan

wr_by_bucket = merged.groupby('fg_bucket')['closed_pnl'].apply(win_rate).reindex(BUCKET_ORDER)

fig, ax = plt.subplots(figsize=(10, 5))
colors = [BUCKET_COLORS[b] for b in wr_by_bucket.index]
bars = ax.bar(wr_by_bucket.index, wr_by_bucket.values,
              color=colors, edgecolor='black', linewidth=0.5)
ax.axhline(50, color='red', linestyle='--', linewidth=1.5, label='50% baseline')
for bar, val in zip(bars, wr_by_bucket.values):
    if not np.isnan(val):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_title("Win Rate by Market Sentiment", fontsize=14, fontweight='bold')
ax.set_xlabel("Sentiment Bucket")
ax.set_ylabel("Win Rate (%)")
ax.set_ylim(0, 110)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/charts/14_winrate_by_sentiment.png", dpi=150)
plt.show()
print("✅ Saved: 14_winrate_by_sentiment.png")
print(f"\nWin Rate by Sentiment:\n{wr_by_bucket.round(1)}")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 3 — Trade Volume (USD) by Sentiment
# ══════════════════════════════════════════════════════════════════════════════
vol_by_bucket = merged.groupby('fg_bucket')['size_usd'].agg(['mean','sum']).reindex(BUCKET_ORDER)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
colors = [BUCKET_COLORS[b] for b in vol_by_bucket.index]

axes[0].bar(vol_by_bucket.index, vol_by_bucket['mean'],
            color=colors, edgecolor='black', linewidth=0.5)
axes[0].set_title("Avg Trade Size (USD) by Sentiment", fontweight='bold')
axes[0].set_xlabel("Sentiment Bucket")
axes[0].set_ylabel("Avg Size USD")
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=15)

axes[1].bar(vol_by_bucket.index, vol_by_bucket['sum'] / 1e6,
            color=colors, edgecolor='black', linewidth=0.5)
axes[1].set_title("Total Volume (USD) by Sentiment", fontweight='bold')
axes[1].set_xlabel("Sentiment Bucket")
axes[1].set_ylabel("Total Volume (Millions USD)")
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=15)

plt.tight_layout()
plt.savefig("outputs/charts/15_volume_by_sentiment.png", dpi=150)
plt.show()
print("✅ Saved: 15_volume_by_sentiment.png")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 4 — BUY vs SELL ratio by Sentiment
# ══════════════════════════════════════════════════════════════════════════════
side_bucket = merged.groupby(['fg_bucket', 'side']).size().unstack(fill_value=0)
side_bucket = side_bucket.reindex(BUCKET_ORDER)
side_bucket_pct = side_bucket.div(side_bucket.sum(axis=1), axis=0) * 100

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

side_bucket.plot(kind='bar', ax=axes[0],
                 color={'BUY': 'mediumseagreen', 'SELL': 'tomato'},
                 edgecolor='black', linewidth=0.4)
axes[0].set_title("BUY vs SELL Count by Sentiment", fontweight='bold')
axes[0].set_xlabel("Sentiment Bucket")
axes[0].set_ylabel("Trade Count")
axes[0].tick_params(axis='x', rotation=15)

side_bucket_pct.plot(kind='bar', stacked=True, ax=axes[1],
                     color={'BUY': 'mediumseagreen', 'SELL': 'tomato'},
                     edgecolor='black', linewidth=0.4)
axes[1].set_title("BUY vs SELL % by Sentiment", fontweight='bold')
axes[1].set_xlabel("Sentiment Bucket")
axes[1].set_ylabel("Percentage (%)")
axes[1].tick_params(axis='x', rotation=15)
axes[1].axhline(50, color='white', linestyle='--', linewidth=1)

plt.tight_layout()
plt.savefig("outputs/charts/16_buy_sell_by_sentiment.png", dpi=150)
plt.show()
print("✅ Saved: 16_buy_sell_by_sentiment.png")
print(f"\nBUY/SELL % by Sentiment:\n{side_bucket_pct.round(1)}")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 5 — Per-Trader Performance by Sentiment
# ══════════════════════════════════════════════════════════════════════════════
trader_sentiment = merged.groupby(['account', 'fg_bucket']).agg(
    total_pnl   =('closed_pnl', 'sum'),
    avg_pnl     =('closed_pnl', 'mean'),
    trade_count =('closed_pnl', 'count'),
    win_rate    =('closed_pnl', win_rate),
    avg_size_usd=('size_usd', 'mean')
).reset_index()

trader_sentiment.to_csv("outputs/reports/trader_performance_by_sentiment.csv", index=False)
print("\n✅ Saved: outputs/reports/trader_performance_by_sentiment.csv")

# Heatmap — avg PnL per trader per sentiment (top 15 traders by total trades)
top15_traders = merged['account'].value_counts().head(15).index.tolist()
ts_top15 = trader_sentiment[trader_sentiment['account'].isin(top15_traders)]
pivot_pnl = ts_top15.pivot(index='account', columns='fg_bucket', values='avg_pnl')
pivot_pnl = pivot_pnl.reindex(columns=BUCKET_ORDER)
pivot_pnl.index = [a[:10] + '...' for a in pivot_pnl.index]

fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(pivot_pnl, annot=True, fmt='.0f', cmap='RdYlGn',
            linewidths=0.5, ax=ax, center=0,
            cbar_kws={'label': 'Avg PnL (USD)'})
ax.set_title("Avg PnL per Trader × Sentiment Bucket\n(Top 15 traders by activity)",
             fontweight='bold')
ax.set_xlabel("Sentiment Bucket")
ax.set_ylabel("Trader (truncated)")
plt.tight_layout()
plt.savefig("outputs/charts/17_trader_sentiment_heatmap.png", dpi=150)
plt.show()
print("✅ Saved: 17_trader_sentiment_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 6 — FG Value vs Daily PnL (scatter + correlation)
# ══════════════════════════════════════════════════════════════════════════════
daily_pnl = merged.groupby('date_only').agg(
    total_pnl =('closed_pnl', 'sum'),
    avg_pnl   =('closed_pnl', 'mean'),
    fg_value  =('fg_value', 'first'),
    fg_bucket =('fg_bucket', 'first'),
    trade_count=('closed_pnl', 'count')
).reset_index()

corr = daily_pnl[['fg_value', 'total_pnl']].corr().iloc[0, 1]
print(f"\n📈 Correlation — FG Value vs Daily Total PnL: {corr:.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
scatter_colors = [BUCKET_COLORS[b] for b in daily_pnl['fg_bucket']]
sc = ax.scatter(daily_pnl['fg_value'], daily_pnl['total_pnl'],
                c=scatter_colors, alpha=0.6, edgecolors='black',
                linewidth=0.3, s=50)

# Trend line
z = np.polyfit(daily_pnl['fg_value'].dropna(),
               daily_pnl['total_pnl'].dropna(), 1)
p = np.poly1d(z)
x_line = np.linspace(daily_pnl['fg_value'].min(), daily_pnl['fg_value'].max(), 100)
ax.plot(x_line, p(x_line), 'navy', linewidth=2, linestyle='--',
        label=f'Trend (corr={corr:.3f})')

ax.axhline(0, color='gray', linewidth=0.8, linestyle=':')
ax.set_title("Fear & Greed Value vs Daily Total PnL", fontsize=13, fontweight='bold')
ax.set_xlabel("Fear & Greed Index Value")
ax.set_ylabel("Daily Total PnL (USD)")
ax.legend()

# Legend for colors
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=BUCKET_COLORS[b], label=b) for b in BUCKET_ORDER]
ax.legend(handles=legend_elements + ax.get_lines(),
          loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig("outputs/charts/18_fg_vs_daily_pnl_scatter.png", dpi=150)
plt.show()
print("✅ Saved: 18_fg_vs_daily_pnl_scatter.png")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 7 — Sentiment on day BEFORE trade (lag analysis)
# ══════════════════════════════════════════════════════════════════════════════
fg_lag = fg[['date_only', 'value', 'bucket']].copy()
fg_lag['date_only'] = fg_lag['date_only'] + pd.Timedelta(days=1)
fg_lag.rename(columns={'value': 'prev_fg_value', 'bucket': 'prev_fg_bucket'}, inplace=True)

merged_lag = ht.merge(fg_lag, on='date_only', how='inner')

lag_pnl = merged_lag.groupby('prev_fg_bucket')['closed_pnl'].agg(
    ['mean', 'count']
).reindex(BUCKET_ORDER)
lag_wr = merged_lag.groupby('prev_fg_bucket')['closed_pnl'].apply(win_rate).reindex(BUCKET_ORDER)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
colors = [BUCKET_COLORS[b] for b in BUCKET_ORDER]

axes[0].bar(BUCKET_ORDER, lag_pnl['mean'], color=colors,
            edgecolor='black', linewidth=0.5)
axes[0].axhline(0, color='black', linewidth=1, linestyle='--')
axes[0].set_title("Avg PnL based on PREVIOUS Day Sentiment\n(Lag-1 Analysis)",
                   fontweight='bold')
axes[0].set_xlabel("Previous Day Sentiment")
axes[0].set_ylabel("Avg PnL (USD)")
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=15)

axes[1].bar(BUCKET_ORDER, lag_wr.values, color=colors,
            edgecolor='black', linewidth=0.5)
axes[1].axhline(50, color='red', linestyle='--', linewidth=1.5)
axes[1].set_title("Win Rate based on PREVIOUS Day Sentiment\n(Lag-1 Analysis)",
                   fontweight='bold')
axes[1].set_xlabel("Previous Day Sentiment")
axes[1].set_ylabel("Win Rate (%)")
axes[1].set_ylim(0, 110)
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=15)

plt.tight_layout()
plt.savefig("outputs/charts/19_lag1_sentiment_analysis.png", dpi=150)
plt.show()
print("✅ Saved: 19_lag1_sentiment_analysis.png")

print(f"\nLag-1 Avg PnL by Prev Sentiment:\n{lag_pnl.round(2)}")
print(f"\nLag-1 Win Rate by Prev Sentiment:\n{lag_wr.round(1)}")

print("\n🎉 Step 4 Complete. Run 05_visualizations.py next.")