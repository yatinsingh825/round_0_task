# 05_visualizations.py
# PURPOSE: Advanced combo charts & dashboard-style visuals for presentation

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
import os

os.makedirs("outputs/charts", exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
merged = pd.read_csv("outputs/reports/merged_trades_sentiment.csv",
                     parse_dates=['date', 'date_only'])
fg     = pd.read_csv("outputs/reports/fear_greed_clean.csv", parse_dates=['date'])
trader_stats = pd.read_csv("outputs/reports/trader_stats_summary.csv")

def bucket(val):
    if val <= 24:   return "Extreme Fear"
    elif val <= 44: return "Fear"
    elif val <= 55: return "Neutral"
    elif val <= 74: return "Greed"
    else:           return "Extreme Greed"

BUCKET_ORDER  = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
BUCKET_COLORS = {
    "Extreme Fear":  "#d73027",
    "Fear":          "#fc8d59",
    "Neutral":       "#fee08b",
    "Greed":         "#91cf60",
    "Extreme Greed": "#1a9850"
}

fg['bucket'] = fg['value'].apply(bucket)
fg['date_only'] = fg['date'].dt.normalize()

def win_rate(x):
    wins  = (x > 0).sum()
    total = (x != 0).sum()
    return (wins / total * 100) if total > 0 else np.nan

# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — MASTER DASHBOARD (4-panel)
# ══════════════════════════════════════════════════════════════════════════════
daily = merged.groupby('date_only').agg(
    total_pnl   =('closed_pnl', 'sum'),
    trade_count =('closed_pnl', 'count'),
    fg_value    =('fg_value', 'first'),
    fg_bucket   =('fg_bucket', 'first')
).reset_index()

fig = plt.figure(figsize=(20, 14))
fig.suptitle("Trader Performance vs Bitcoin Market Sentiment — Master Dashboard",
             fontsize=16, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# Panel 1 — FG index over time with bucket colors
ax1 = fig.add_subplot(gs[0, :])
for i in range(len(fg) - 1):
    ax1.fill_between(
        [fg['date'].iloc[i], fg['date'].iloc[i+1]],
        [fg['value'].iloc[i], fg['value'].iloc[i+1]],
        color=BUCKET_COLORS[fg['bucket'].iloc[i]], alpha=0.6
    )
ax1.plot(fg['date'], fg['value'], color='black', linewidth=0.6, alpha=0.5)
ax1.set_title("Bitcoin Fear & Greed Index (Color-coded by Bucket)", fontweight='bold')
ax1.set_ylabel("FG Value")
ax1.set_ylim(0, 100)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
legend_patches = [mpatches.Patch(color=BUCKET_COLORS[b], label=b) for b in BUCKET_ORDER]
ax1.legend(handles=legend_patches, loc='upper left', fontsize=7, ncol=5)

# Panel 2 — Avg PnL by bucket
ax2 = fig.add_subplot(gs[1, 0])
pnl_b = merged.groupby('fg_bucket')['closed_pnl'].mean().reindex(BUCKET_ORDER)
colors = [BUCKET_COLORS[b] for b in BUCKET_ORDER]
bars = ax2.bar(BUCKET_ORDER, pnl_b.values, color=colors, edgecolor='black', linewidth=0.5)
ax2.axhline(0, color='black', linewidth=1, linestyle='--')
for bar, val in zip(bars, pnl_b.values):
    ax2.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 2,
             f'${val:.0f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
ax2.set_title("Avg Trade PnL by Sentiment", fontweight='bold')
ax2.set_ylabel("Avg PnL (USD)")
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=20, fontsize=8)

# Panel 3 — Win rate by bucket
ax3 = fig.add_subplot(gs[1, 1])
wr_b = merged.groupby('fg_bucket')['closed_pnl'].apply(win_rate).reindex(BUCKET_ORDER)
bars = ax3.bar(BUCKET_ORDER, wr_b.values, color=colors, edgecolor='black', linewidth=0.5)
ax3.axhline(50, color='red', linestyle='--', linewidth=1.5)
for bar, val in zip(bars, wr_b.values):
    if not np.isnan(val):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')
ax3.set_title("Win Rate by Sentiment", fontweight='bold')
ax3.set_ylabel("Win Rate (%)")
ax3.set_ylim(0, 110)
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=20, fontsize=8)

# Panel 4 — Daily PnL over time with FG color
ax4 = fig.add_subplot(gs[2, 0])
scatter_colors = [BUCKET_COLORS.get(b, 'gray') for b in daily['fg_bucket']]
ax4.bar(daily['date_only'], daily['total_pnl'],
        color=scatter_colors, alpha=0.75, width=1)
ax4.axhline(0, color='black', linewidth=0.8)
ax4.set_title("Daily Total PnL (colored by sentiment)", fontweight='bold')
ax4.set_ylabel("Total PnL (USD)")
ax4.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
plt.setp(ax4.xaxis.get_majorticklabels(), rotation=30, fontsize=7)

# Panel 5 — BUY/SELL % by sentiment
ax5 = fig.add_subplot(gs[2, 1])
side_b = merged.groupby(['fg_bucket', 'side']).size().unstack(fill_value=0).reindex(BUCKET_ORDER)
side_b_pct = side_b.div(side_b.sum(axis=1), axis=0) * 100
buy_vals  = side_b_pct.get('BUY',  pd.Series([0]*5, index=BUCKET_ORDER))
sell_vals = side_b_pct.get('SELL', pd.Series([0]*5, index=BUCKET_ORDER))
x = np.arange(len(BUCKET_ORDER))
ax5.bar(x, buy_vals.values,  label='BUY',  color='mediumseagreen', edgecolor='black', linewidth=0.4)
ax5.bar(x, sell_vals.values, bottom=buy_vals.values,
        label='SELL', color='tomato', edgecolor='black', linewidth=0.4)
ax5.axhline(50, color='white', linestyle='--', linewidth=1)
ax5.set_xticks(x)
ax5.set_xticklabels(BUCKET_ORDER, rotation=20, fontsize=8)
ax5.set_title("BUY vs SELL % by Sentiment", fontweight='bold')
ax5.set_ylabel("Percentage (%)")
ax5.legend(fontsize=8)

plt.savefig("outputs/charts/20_master_dashboard.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 20_master_dashboard.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — Cumulative PnL Over Time (top 5 traders)
# ══════════════════════════════════════════════════════════════════════════════
top5 = trader_stats.sort_values('total_pnl', ascending=False).head(5)['account'].tolist()
palette = ['#e41a1c','#377eb8','#4daf4a','#984ea3','#ff7f00']

fig, ax = plt.subplots(figsize=(16, 6))
for trader, color in zip(top5, palette):
    t_data = merged[merged['account'] == trader].sort_values('date')
    t_data = t_data.copy()
    t_data['cum_pnl'] = t_data['closed_pnl'].cumsum()
    ax.plot(t_data['date'], t_data['cum_pnl'],
            label=trader[:12] + '...', linewidth=1.8, color=color)

# shade background by sentiment
fg_sorted = fg.sort_values('date_only')
for i in range(len(fg_sorted) - 1):
    ax.axvspan(fg_sorted['date_only'].iloc[i],
               fg_sorted['date_only'].iloc[i+1],
               alpha=0.04,
               color=BUCKET_COLORS[fg_sorted['bucket'].iloc[i]])

ax.set_title("Cumulative PnL Over Time — Top 5 Traders\n(background shaded by sentiment)",
             fontsize=13, fontweight='bold')
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative PnL (USD)")
ax.legend(fontsize=8, loc='upper left')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/charts/21_cumulative_pnl_top5.png", dpi=150)
plt.show()
print("✅ Saved: 21_cumulative_pnl_top5.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — Monthly PnL Heatmap (traders × months)
# ══════════════════════════════════════════════════════════════════════════════
merged['year_month'] = merged['date'].dt.to_period('M').astype(str)
top10_t = trader_stats.sort_values('total_pnl', ascending=False).head(10)['account'].tolist()
m_data  = merged[merged['account'].isin(top10_t)]
pivot   = m_data.pivot_table(index='account', columns='year_month',
                              values='closed_pnl', aggfunc='sum', fill_value=0)
pivot.index = [a[:10]+'...' for a in pivot.index]

fig, ax = plt.subplots(figsize=(22, 6))
sns.heatmap(pivot, cmap='RdYlGn', center=0, ax=ax,
            linewidths=0.3, cbar_kws={'label': 'Total PnL (USD)'},
            xticklabels=True)
ax.set_title("Monthly PnL Heatmap — Top 10 Traders", fontsize=13, fontweight='bold')
ax.set_xlabel("Month")
ax.set_ylabel("Trader")
plt.xticks(rotation=90, fontsize=7)
plt.tight_layout()
plt.savefig("outputs/charts/22_monthly_pnl_heatmap.png", dpi=150)
plt.show()
print("✅ Saved: 22_monthly_pnl_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — Sentiment vs Trade Count vs Avg PnL (Bubble Chart)
# ══════════════════════════════════════════════════════════════════════════════
bubble = merged.groupby('fg_bucket').agg(
    avg_pnl     =('closed_pnl', 'mean'),
    trade_count =('closed_pnl', 'count'),
    win_rate    =('closed_pnl', win_rate),
    total_vol   =('size_usd', 'sum')
).reindex(BUCKET_ORDER).reset_index()

fig, ax = plt.subplots(figsize=(11, 7))
for _, row in bubble.iterrows():
    ax.scatter(row['win_rate'], row['avg_pnl'],
               s=row['trade_count'] / 3,
               color=BUCKET_COLORS[row['fg_bucket']],
               edgecolors='black', linewidth=0.8, alpha=0.85,
               zorder=3)
    ax.annotate(row['fg_bucket'],
                xy=(row['win_rate'], row['avg_pnl']),
                xytext=(8, 4), textcoords='offset points',
                fontsize=9, fontweight='bold')

ax.set_title("Sentiment Bubble Chart\nX=Win Rate | Y=Avg PnL | Size=Trade Count",
             fontsize=13, fontweight='bold')
ax.set_xlabel("Win Rate (%)")
ax.set_ylabel("Avg PnL (USD)")
ax.axhline(0,  color='gray', linestyle='--', linewidth=0.8)
ax.axvline(50, color='gray', linestyle='--', linewidth=0.8)
plt.tight_layout()
plt.savefig("outputs/charts/23_bubble_chart.png", dpi=150)
plt.show()
print("✅ Saved: 23_bubble_chart.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 — Rolling 30-day Win Rate vs FG Index
# ══════════════════════════════════════════════════════════════════════════════
daily_wr = merged.groupby('date_only')['closed_pnl'].apply(win_rate).reset_index()
daily_wr.columns = ['date_only', 'win_rate']
daily_wr = daily_wr.merge(
    fg[['date_only', 'value']].rename(columns={'value': 'fg_value'}),
    on='date_only', how='left'
)
daily_wr.sort_values('date_only', inplace=True)
daily_wr['roll_wr'] = daily_wr['win_rate'].rolling(30, min_periods=5).mean()
daily_wr['roll_fg'] = daily_wr['fg_value'].rolling(30, min_periods=5).mean()

fig, ax1 = plt.subplots(figsize=(16, 6))
ax2 = ax1.twinx()

ax1.plot(daily_wr['date_only'], daily_wr['roll_wr'],
         color='steelblue', linewidth=2, label='30d Rolling Win Rate')
ax1.set_ylabel("Win Rate (%)", color='steelblue')
ax1.tick_params(axis='y', labelcolor='steelblue')
ax1.set_ylim(0, 120)

ax2.plot(daily_wr['date_only'], daily_wr['roll_fg'],
         color='darkorange', linewidth=2, linestyle='--', label='30d Rolling FG Index')
ax2.set_ylabel("Fear & Greed Value", color='darkorange')
ax2.tick_params(axis='y', labelcolor='darkorange')
ax2.set_ylim(0, 100)

ax1.set_title("30-Day Rolling Win Rate vs Fear & Greed Index",
              fontsize=13, fontweight='bold')
ax1.set_xlabel("Date")
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower left', fontsize=9)
plt.tight_layout()
plt.savefig("outputs/charts/24_rolling_winrate_vs_fg.png", dpi=150)
plt.show()
print("✅ Saved: 24_rolling_winrate_vs_fg.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 6 — Coin Performance by Sentiment (top 6 coins)
# ══════════════════════════════════════════════════════════════════════════════
top6_coins = merged['coin'].value_counts().head(6).index.tolist()
coin_sent  = merged[merged['coin'].isin(top6_coins)].groupby(
    ['coin', 'fg_bucket']
)['closed_pnl'].mean().unstack().reindex(columns=BUCKET_ORDER)

fig, ax = plt.subplots(figsize=(14, 6))
x      = np.arange(len(top6_coins))
width  = 0.15
for i, bucket_name in enumerate(BUCKET_ORDER):
    vals = [coin_sent.loc[c, bucket_name] if c in coin_sent.index else 0
            for c in top6_coins]
    ax.bar(x + i * width, vals, width,
           label=bucket_name, color=BUCKET_COLORS[bucket_name],
           edgecolor='black', linewidth=0.3)

ax.set_xticks(x + width * 2)
ax.set_xticklabels(top6_coins, fontsize=10)
ax.axhline(0, color='black', linewidth=0.8)
ax.set_title("Avg PnL per Coin × Sentiment Bucket (Top 6 Coins)",
             fontsize=13, fontweight='bold')
ax.set_xlabel("Coin")
ax.set_ylabel("Avg PnL (USD)")
ax.legend(fontsize=8, loc='upper right')
plt.tight_layout()
plt.savefig("outputs/charts/25_coin_pnl_by_sentiment.png", dpi=150)
plt.show()
print("✅ Saved: 25_coin_pnl_by_sentiment.png")

print("\n🎉 Step 5 Complete. Run 06_insights_summary.py next.")