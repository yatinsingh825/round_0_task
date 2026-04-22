# 02_eda_sentiment.py
# PURPOSE: Exploratory Data Analysis on Fear & Greed Index alone

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os

os.makedirs("outputs/charts", exist_ok=True)

# ── Load cleaned Fear & Greed ──────────────────────────────────────────────────
fg = pd.read_csv("outputs/reports/fear_greed_clean.csv", parse_dates=['date'])
fg.sort_values('date', inplace=True)
fg.reset_index(drop=True, inplace=True)

print("=" * 60)
print("FEAR & GREED EDA")
print("=" * 60)
print(f"Shape: {fg.shape}")
print(f"Date range: {fg['date'].min().date()} → {fg['date'].max().date()}")
print(f"\nClassification counts:\n{fg['classification'].value_counts()}")
print(f"\nValue stats:\n{fg['value'].describe()}")

# ── CLASSIFICATION MAPPING for ordering ───────────────────────────────────────
# Standard Fear & Greed buckets
def bucket(val):
    if val <= 24:   return "Extreme Fear"
    elif val <= 44: return "Fear"
    elif val <= 55: return "Neutral"
    elif val <= 74: return "Greed"
    else:           return "Extreme Greed"

fg['bucket'] = fg['value'].apply(bucket)
BUCKET_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
BUCKET_COLORS = {
    "Extreme Fear":  "#d73027",
    "Fear":          "#fc8d59",
    "Neutral":       "#fee08b",
    "Greed":         "#91cf60",
    "Extreme Greed": "#1a9850"
}

print(f"\nBucket counts:\n{fg['bucket'].value_counts()}")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 1 — Fear & Greed Value Over Time
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(fg['date'], fg['value'], linewidth=0.8, color='steelblue', alpha=0.7)

# Color-fill bands
ax.axhspan(0,  25, alpha=0.08, color='red',        label='Extreme Fear')
ax.axhspan(25, 45, alpha=0.08, color='orange',     label='Fear')
ax.axhspan(45, 55, alpha=0.08, color='yellow',     label='Neutral')
ax.axhspan(55, 75, alpha=0.08, color='lightgreen', label='Greed')
ax.axhspan(75,100, alpha=0.08, color='green',      label='Extreme Greed')

ax.set_title("Bitcoin Fear & Greed Index Over Time", fontsize=15, fontweight='bold')
ax.set_xlabel("Date")
ax.set_ylabel("Fear & Greed Value (0–100)")
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
ax.legend(loc='upper left', fontsize=8)
ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig("outputs/charts/01_fg_over_time.png", dpi=150)
plt.show()
print("✅ Saved: 01_fg_over_time.png")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Classification Distribution (Pie + Bar side by side)
# ══════════════════════════════════════════════════════════════════════════════
bucket_counts = fg['bucket'].value_counts().reindex(BUCKET_ORDER).dropna()
colors = [BUCKET_COLORS[b] for b in bucket_counts.index]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Pie
axes[0].pie(
    bucket_counts.values,
    labels=bucket_counts.index,
    colors=colors,
    autopct='%1.1f%%',
    startangle=140,
    textprops={'fontsize': 10}
)
axes[0].set_title("Sentiment Distribution (Pie)", fontweight='bold')

# Bar
bars = axes[1].bar(bucket_counts.index, bucket_counts.values, color=colors, edgecolor='black', linewidth=0.5)
for bar, val in zip(bars, bucket_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 str(val), ha='center', va='bottom', fontsize=9)
axes[1].set_title("Sentiment Distribution (Count)", fontweight='bold')
axes[1].set_xlabel("Sentiment Bucket")
axes[1].set_ylabel("Number of Days")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/charts/02_fg_distribution.png", dpi=150)
plt.show()
print("✅ Saved: 02_fg_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 3 — Monthly Average Sentiment
# ══════════════════════════════════════════════════════════════════════════════
fg['year_month'] = fg['date'].dt.to_period('M')
monthly_avg = fg.groupby('year_month')['value'].mean().reset_index()
monthly_avg['year_month_str'] = monthly_avg['year_month'].astype(str)

fig, ax = plt.subplots(figsize=(16, 5))
bar_colors = [BUCKET_COLORS[bucket(v)] for v in monthly_avg['value']]
bars = ax.bar(monthly_avg['year_month_str'], monthly_avg['value'], color=bar_colors, edgecolor='black', linewidth=0.3)
ax.axhline(50, color='gray', linestyle='--', linewidth=1, label='Neutral (50)')
ax.set_title("Monthly Average Fear & Greed Value", fontsize=14, fontweight='bold')
ax.set_xlabel("Month")
ax.set_ylabel("Avg Value")
plt.xticks(rotation=90, fontsize=7)
ax.set_ylim(0, 100)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/charts/03_monthly_avg_sentiment.png", dpi=150)
plt.show()
print("✅ Saved: 03_monthly_avg_sentiment.png")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 4 — Sentiment Transition Heatmap (what follows what?)
# ══════════════════════════════════════════════════════════════════════════════
fg['next_bucket'] = fg['bucket'].shift(-1)
transition = fg.groupby(['bucket', 'next_bucket']).size().unstack(fill_value=0)
transition = transition.reindex(index=BUCKET_ORDER, columns=BUCKET_ORDER, fill_value=0)
transition_pct = transition.div(transition.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    transition_pct,
    annot=True, fmt='.1f', cmap='RdYlGn',
    linewidths=0.5, ax=ax, cbar_kws={'label': '% Next Day'}
)
ax.set_title("Sentiment Transition Matrix\n(% chance of next-day sentiment)", fontweight='bold')
ax.set_xlabel("Next Day Sentiment")
ax.set_ylabel("Current Day Sentiment")
plt.tight_layout()
plt.savefig("outputs/charts/04_sentiment_transition_heatmap.png", dpi=150)
plt.show()
print("✅ Saved: 04_sentiment_transition_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# PLOT 5 — Rolling 30-day Average Sentiment
# ══════════════════════════════════════════════════════════════════════════════
fg['rolling_30'] = fg['value'].rolling(window=30, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(fg['date'], fg['value'], alpha=0.3, color='steelblue', linewidth=0.8, label='Daily Value')
ax.plot(fg['date'], fg['rolling_30'], color='darkblue', linewidth=2, label='30-Day Rolling Avg')
ax.axhline(50, color='gray', linestyle='--', linewidth=1, label='Neutral')
ax.set_title("Fear & Greed — 30-Day Rolling Average", fontsize=14, fontweight='bold')
ax.set_xlabel("Date")
ax.set_ylabel("Value")
ax.legend()
ax.set_ylim(0, 100)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/charts/05_rolling_avg_sentiment.png", dpi=150)
plt.show()
print("✅ Saved: 05_rolling_avg_sentiment.png")

# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY STATS — Save to CSV
# ══════════════════════════════════════════════════════════════════════════════
summary = fg.groupby('bucket')['value'].agg(['count','mean','min','max','std'])
summary.index = pd.CategoricalIndex(summary.index, categories=BUCKET_ORDER, ordered=True)
summary = summary.sort_index()
summary.to_csv("outputs/reports/fg_summary_stats.csv")
print(f"\n📊 Summary by Bucket:\n{summary}")
print("\n✅ Saved: outputs/reports/fg_summary_stats.csv")

print("\n🎉 Step 2 Complete. Run 03_eda_trades.py next.")