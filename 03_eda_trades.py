# 03_eda_trades.py
# PURPOSE: Exploratory Data Analysis on Historical Trades data alone

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
import os

os.makedirs("outputs/charts", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# ── Load cleaned trades ────────────────────────────────────────────────────────
ht = pd.read_csv("outputs/reports/historical_trades_clean.csv",
                 parse_dates=['date', 'date_only'])
ht.sort_values('date', inplace=True)
ht.reset_index(drop=True, inplace=True)

print("=" * 60)
print("HISTORICAL TRADES EDA")
print("=" * 60)
print(f"Shape: {ht.shape}")
print(f"Date range: {ht['date'].min().date()} → {ht['date'].max().date()}")
print(f"Unique traders: {ht['account'].nunique()}")
print(f"Unique coins: {ht['coin'].nunique()}")
print(f"\nSide counts:\n{ht['side'].value_counts()}")
print(f"\nDirection counts:\n{ht['direction'].value_counts()}")
print(f"\nClosed PnL stats:\n{ht['closed_pnl'].describe()}")
print(f"\nSize USD stats:\n{ht['size_usd'].describe()}")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 1 — Daily Trade Volume (USD) Over Time
# ══════════════════════════════════════════════════════════════════════════════
daily_vol = ht.groupby('date_only')['size_usd'].sum().reset_index()
daily_vol.columns = ['date', 'volume_usd']

fig, ax = plt.subplots(figsize=(16, 5))
ax.bar(daily_vol['date'], daily_vol['volume_usd'] / 1e6,
       color='steelblue', alpha=0.7, width=1)
ax.set_title("Daily Trading Volume (USD) Over Time", fontsize=14, fontweight='bold')
ax.set_xlabel("Date")
ax.set_ylabel("Volume (Millions USD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/charts/06_daily_volume.png", dpi=150)
plt.show()
print("✅ Saved: 06_daily_volume.png")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Daily Trade Count Over Time
# ══════════════════════════════════════════════════════════════════════════════
daily_count = ht.groupby('date_only').size().reset_index(name='trade_count')

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(daily_count['date_only'], daily_count['trade_count'],
        color='darkorange', linewidth=0.9, alpha=0.85)
ax.fill_between(daily_count['date_only'], daily_count['trade_count'],
                alpha=0.2, color='darkorange')
ax.set_title("Daily Trade Count Over Time", fontsize=14, fontweight='bold')
ax.set_xlabel("Date")
ax.set_ylabel("Number of Trades")
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/charts/07_daily_trade_count.png", dpi=150)
plt.show()
print("✅ Saved: 07_daily_trade_count.png")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 3 — Top 10 Most Traded Coins
# ══════════════════════════════════════════════════════════════════════════════
top_coins = ht.groupby('coin').agg(
    trade_count=('coin', 'count'),
    total_volume_usd=('size_usd', 'sum'),
    total_pnl=('closed_pnl', 'sum')
).sort_values('trade_count', ascending=False).head(10)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# By trade count
axes[0].barh(top_coins.index[::-1], top_coins['trade_count'][::-1],
             color='steelblue', edgecolor='black', linewidth=0.4)
axes[0].set_title("Top 10 Coins by Trade Count", fontweight='bold')
axes[0].set_xlabel("Number of Trades")

# By volume
axes[1].barh(top_coins.index[::-1], top_coins['total_volume_usd'][::-1] / 1e6,
             color='darkorange', edgecolor='black', linewidth=0.4)
axes[1].set_title("Top 10 Coins by Volume (USD)", fontweight='bold')
axes[1].set_xlabel("Volume (Millions USD)")

plt.tight_layout()
plt.savefig("outputs/charts/08_top_coins.png", dpi=150)
plt.show()
print("✅ Saved: 08_top_coins.png")
print(f"\nTop 10 coins:\n{top_coins}")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 4 — PnL Distribution (closed trades only)
# ══════════════════════════════════════════════════════════════════════════════
pnl_data = ht[ht['closed_pnl'] != 0]['closed_pnl'].dropna()
pnl_clipped = pnl_data.clip(
    lower=pnl_data.quantile(0.01),
    upper=pnl_data.quantile(0.99)
)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Histogram
axes[0].hist(pnl_clipped, bins=100, color='mediumseagreen', edgecolor='black',
             linewidth=0.3, alpha=0.8)
axes[0].axvline(0, color='red', linestyle='--', linewidth=1.5, label='Break Even')
axes[0].axvline(pnl_clipped.mean(), color='blue', linestyle='--',
                linewidth=1.5, label=f'Mean={pnl_clipped.mean():.2f}')
axes[0].set_title("Closed PnL Distribution (1–99th pct)", fontweight='bold')
axes[0].set_xlabel("Closed PnL (USD)")
axes[0].set_ylabel("Frequency")
axes[0].legend()

# Win vs Loss pie
wins  = (pnl_data > 0).sum()
losses = (pnl_data < 0).sum()
axes[1].pie([wins, losses],
            labels=[f'Winning ({wins})', f'Losing ({losses})'],
            colors=['mediumseagreen', 'tomato'],
            autopct='%1.1f%%', startangle=90,
            textprops={'fontsize': 11})
axes[1].set_title("Win vs Loss Trade Count", fontweight='bold')

plt.tight_layout()
plt.savefig("outputs/charts/09_pnl_distribution.png", dpi=150)
plt.show()
print("✅ Saved: 09_pnl_distribution.png")
print(f"\nWins: {wins} | Losses: {losses} | Win Rate: {wins/(wins+losses)*100:.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 5 — Top 10 Traders by Total PnL
# ══════════════════════════════════════════════════════════════════════════════
trader_stats = ht.groupby('account').agg(
    total_pnl      =('closed_pnl', 'sum'),
    trade_count    =('account', 'count'),
    total_vol_usd  =('size_usd', 'sum'),
    avg_pnl        =('closed_pnl', 'mean'),
    win_trades     =('closed_pnl', lambda x: (x > 0).sum()),
    loss_trades    =('closed_pnl', lambda x: (x < 0).sum()),
).reset_index()

trader_stats['win_rate'] = (
    trader_stats['win_trades'] /
    (trader_stats['win_trades'] + trader_stats['loss_trades'])
) * 100

top10_pnl  = trader_stats.sort_values('total_pnl', ascending=False).head(10)
bot10_pnl  = trader_stats.sort_values('total_pnl', ascending=True).head(10)

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Top 10 profitable
colors_top = ['mediumseagreen'] * 10
axes[0].barh(
    [a[:10] + '...' for a in top10_pnl['account']],
    top10_pnl['total_pnl'],
    color=colors_top, edgecolor='black', linewidth=0.4
)
axes[0].set_title("Top 10 Traders — Highest PnL", fontweight='bold')
axes[0].set_xlabel("Total Closed PnL (USD)")

# Bottom 10 (biggest losers)
colors_bot = ['tomato'] * 10
axes[1].barh(
    [a[:10] + '...' for a in bot10_pnl['account']],
    bot10_pnl['total_pnl'],
    color=colors_bot, edgecolor='black', linewidth=0.4
)
axes[1].set_title("Bottom 10 Traders — Lowest PnL", fontweight='bold')
axes[1].set_xlabel("Total Closed PnL (USD)")

plt.tight_layout()
plt.savefig("outputs/charts/10_top_bottom_traders.png", dpi=150)
plt.show()
print("✅ Saved: 10_top_bottom_traders.png")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 6 — BUY vs SELL ratio over time (monthly)
# ══════════════════════════════════════════════════════════════════════════════
ht['year_month'] = ht['date'].dt.to_period('M')
side_monthly = ht.groupby(['year_month', 'side']).size().unstack(fill_value=0)
side_monthly.index = side_monthly.index.astype(str)

fig, ax = plt.subplots(figsize=(16, 5))
side_monthly.plot(kind='bar', stacked=True, ax=ax,
                  color={'BUY': 'mediumseagreen', 'SELL': 'tomato'},
                  edgecolor='black', linewidth=0.2, width=0.85)
ax.set_title("Monthly BUY vs SELL Trade Count", fontsize=14, fontweight='bold')
ax.set_xlabel("Month")
ax.set_ylabel("Number of Trades")
plt.xticks(rotation=90, fontsize=7)
plt.tight_layout()
plt.savefig("outputs/charts/11_buy_sell_monthly.png", dpi=150)
plt.show()
print("✅ Saved: 11_buy_sell_monthly.png")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 7 — Trade Size Distribution (USD) — box plot by coin (top 8)
# ══════════════════════════════════════════════════════════════════════════════
top8_coins = ht['coin'].value_counts().head(8).index.tolist()
ht_top8 = ht[ht['coin'].isin(top8_coins)]

fig, ax = plt.subplots(figsize=(14, 6))
ht_top8.boxplot(column='size_usd', by='coin', ax=ax,
                patch_artist=True,
                medianprops=dict(color='red', linewidth=2))
ax.set_title("Trade Size (USD) by Top 8 Coins", fontweight='bold')
ax.set_xlabel("Coin")
ax.set_ylabel("Size USD")
plt.suptitle("")
plt.yscale('log')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("outputs/charts/12_size_usd_by_coin.png", dpi=150)
plt.show()
print("✅ Saved: 12_size_usd_by_coin.png")

# ══════════════════════════════════════════════════════════════════════════════
# SAVE trader stats summary
# ══════════════════════════════════════════════════════════════════════════════
trader_stats.sort_values('total_pnl', ascending=False).to_csv(
    "outputs/reports/trader_stats_summary.csv", index=False
)
print("\n✅ Saved: outputs/reports/trader_stats_summary.csv")

print(f"\n📊 Trader Summary:")
print(f"  Total traders       : {len(trader_stats)}")
print(f"  Profitable traders  : {(trader_stats['total_pnl'] > 0).sum()}")
print(f"  Losing traders      : {(trader_stats['total_pnl'] < 0).sum()}")
print(f"  Avg win rate        : {trader_stats['win_rate'].mean():.1f}%")
print(f"  Avg PnL per trader  : ${trader_stats['total_pnl'].mean():,.2f}")
print(f"  Best trader PnL     : ${trader_stats['total_pnl'].max():,.2f}")
print(f"  Worst trader PnL    : ${trader_stats['total_pnl'].min():,.2f}")

print("\n🎉 Step 3 Complete. Run 04_merge_and_analysis.py next.")