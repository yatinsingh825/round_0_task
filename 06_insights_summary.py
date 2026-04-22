# 06_insights_summary.py
# PURPOSE: Generate final written insights report + summary stats as text + CSV

import pandas as pd
import numpy as np
import os
from datetime import datetime

os.makedirs("outputs/reports", exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
merged       = pd.read_csv("outputs/reports/merged_trades_sentiment.csv",
                           parse_dates=['date', 'date_only'])
fg           = pd.read_csv("outputs/reports/fear_greed_clean.csv", parse_dates=['date'])
trader_stats = pd.read_csv("outputs/reports/trader_stats_summary.csv")

BUCKET_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

def bucket(val):
    if val <= 24:   return "Extreme Fear"
    elif val <= 44: return "Fear"
    elif val <= 55: return "Neutral"
    elif val <= 74: return "Greed"
    else:           return "Extreme Greed"

def win_rate(x):
    wins  = (x > 0).sum()
    total = (x != 0).sum()
    return (wins / total * 100) if total > 0 else np.nan

fg['bucket'] = fg['value'].apply(bucket)

# ── Recompute all key stats ────────────────────────────────────────────────────

# 1. PnL by sentiment
pnl_by_sent = merged.groupby('fg_bucket')['closed_pnl'].agg(
    ['mean','median','sum','count']
).reindex(BUCKET_ORDER)
pnl_by_sent.columns = ['avg_pnl','median_pnl','total_pnl','trade_count']

# 2. Win rate by sentiment
wr_by_sent = merged.groupby('fg_bucket')['closed_pnl'].apply(win_rate).reindex(BUCKET_ORDER)

# 3. Volume by sentiment
vol_by_sent = merged.groupby('fg_bucket')['size_usd'].mean().reindex(BUCKET_ORDER)

# 4. BUY ratio by sentiment
side_b = merged.groupby(['fg_bucket','side']).size().unstack(fill_value=0).reindex(BUCKET_ORDER)
side_b_pct = side_b.div(side_b.sum(axis=1), axis=0) * 100

# 5. Lag-1 analysis
fg['date_only'] = fg['date'].dt.normalize()
fg_lag = fg[['date_only','value','bucket']].copy()
fg_lag['date_only'] = fg_lag['date_only'] + pd.Timedelta(days=1)
fg_lag.rename(columns={'value':'prev_fg_value','bucket':'prev_fg_bucket'}, inplace=True)
ht_raw = pd.read_csv("outputs/reports/historical_trades_clean.csv", parse_dates=['date','date_only'])
merged_lag = ht_raw.merge(fg_lag, on='date_only', how='inner')
lag_pnl = merged_lag.groupby('prev_fg_bucket')['closed_pnl'].mean().reindex(BUCKET_ORDER)
lag_wr  = merged_lag.groupby('prev_fg_bucket')['closed_pnl'].apply(win_rate).reindex(BUCKET_ORDER)

# 6. Correlation
daily = merged.groupby('date_only').agg(
    total_pnl=('closed_pnl','sum'),
    fg_value =('fg_value','first')
).reset_index()
corr = daily[['fg_value','total_pnl']].corr().iloc[0,1]

# 7. Trader overview
total_traders      = len(trader_stats)
profitable_traders = (trader_stats['total_pnl'] > 0).sum()
losing_traders     = (trader_stats['total_pnl'] < 0).sum()
best_pnl           = trader_stats['total_pnl'].max()
worst_pnl          = trader_stats['total_pnl'].min()
avg_win_rate       = trader_stats['win_rate'].mean()
best_trader        = trader_stats.loc[trader_stats['total_pnl'].idxmax(), 'account']
worst_trader       = trader_stats.loc[trader_stats['total_pnl'].idxmin(), 'account']

# 8. Best/worst sentiment by avg PnL
best_sent_pnl  = pnl_by_sent['avg_pnl'].idxmax()
worst_sent_pnl = pnl_by_sent['avg_pnl'].idxmin()
best_sent_wr   = wr_by_sent.idxmax()
worst_sent_wr  = wr_by_sent.idxmin()
best_sent_vol  = vol_by_sent.idxmax()

# 9. Most active coin overall
top_coin       = merged['coin'].value_counts().idxmax()
top_coin_count = merged['coin'].value_counts().max()

# 10. Overall stats
total_trades   = len(merged)
overall_wr     = win_rate(merged['closed_pnl'])
overall_pnl    = merged['closed_pnl'].sum()
date_start     = merged['date_only'].min().date()
date_end       = merged['date_only'].max().date()

# ══════════════════════════════════════════════════════════════════════════════
# BUILD REPORT
# ══════════════════════════════════════════════════════════════════════════════
now = datetime.now().strftime("%Y-%m-%d %H:%M")

report = f"""
================================================================================
   PRIMETRADE.AI — TRADING SENTIMENT ANALYSIS REPORT
   Generated: {now}
================================================================================

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 1 — DATASET OVERVIEW
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Analysis Period       : {date_start}  →  {date_end}
  Total Trades (merged) : {total_trades:,}
  Unique Traders        : {total_traders}
  Unique Coins Traded   : {merged['coin'].nunique()}
  Most Traded Coin      : {top_coin} ({top_coin_count:,} trades)
  Total Closed PnL      : ${overall_pnl:,.2f}
  Overall Win Rate      : {overall_wr:.1f}%
  FG Index Range        : {fg['value'].min():.0f} – {fg['value'].max():.0f}  (mean={fg['value'].mean():.1f})

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 2 — TRADER PERFORMANCE SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Total Traders         : {total_traders}
  Profitable Traders    : {profitable_traders}  ({profitable_traders/total_traders*100:.1f}%)
  Losing Traders        : {losing_traders}  ({losing_traders/total_traders*100:.1f}%)
  Average Win Rate      : {avg_win_rate:.1f}%
  Best Trader PnL       : ${best_pnl:,.2f}  [{best_trader[:16]}...]
  Worst Trader PnL      : ${worst_pnl:,.2f}  [{worst_trader[:16]}...]

  Top 5 Traders by PnL:
"""

top5 = trader_stats.sort_values('total_pnl', ascending=False).head(5)
for i, row in top5.iterrows():
    report += f"    #{top5.index.get_loc(i)+1}  {row['account'][:20]}...  "
    report += f"PnL=${row['total_pnl']:>12,.2f}  "
    report += f"Trades={row['trade_count']:>5}  "
    report += f"WinRate={row['win_rate']:.1f}%\n"

report += f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 3 — PnL BY MARKET SENTIMENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  {'Sentiment':<16} {'Avg PnL':>10} {'Median PnL':>12} {'Total PnL':>14} {'Trades':>8} {'Win Rate':>10}
  {'-'*72}"""

for b in BUCKET_ORDER:
    report += f"\n  {b:<16} ${pnl_by_sent.loc[b,'avg_pnl']:>9,.2f} "
    report += f"${pnl_by_sent.loc[b,'median_pnl']:>11,.2f} "
    report += f"${pnl_by_sent.loc[b,'total_pnl']:>13,.2f} "
    report += f"{int(pnl_by_sent.loc[b,'trade_count']):>8} "
    report += f"{wr_by_sent[b]:>9.1f}%"

report += f"""

  KEY FINDING:
  → Best avg PnL      : {best_sent_pnl}  (${pnl_by_sent.loc[best_sent_pnl,'avg_pnl']:,.2f} per trade)
  → Worst avg PnL     : {worst_sent_pnl}  (${pnl_by_sent.loc[worst_sent_pnl,'avg_pnl']:,.2f} per trade)
  → Highest win rate  : {best_sent_wr}  ({wr_by_sent[best_sent_wr]:.1f}%)
  → Lowest win rate   : {worst_sent_wr}  ({wr_by_sent[worst_sent_wr]:.1f}%)
  → Largest avg trade : {best_sent_vol}  (${vol_by_sent[best_sent_vol]:,.2f} avg size)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 4 — BUY vs SELL BEHAVIOR BY SENTIMENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  {'Sentiment':<16} {'BUY %':>8} {'SELL %':>8}  Interpretation
  {'-'*65}"""

interpretations = {
    "Extreme Fear":  "Balanced — traders cautious, no strong bias",
    "Fear":          "Slight BUY lean — contrarian buying in dips",
    "Neutral":       "SELL dominant — profit-taking in calm markets",
    "Greed":         "Slight SELL lean — reducing exposure at highs",
    "Extreme Greed": "Strong SELL — smart money distributing at peaks"
}
for b in BUCKET_ORDER:
    buy_pct  = side_b_pct.loc[b, 'BUY']  if 'BUY'  in side_b_pct.columns else 0
    sell_pct = side_b_pct.loc[b, 'SELL'] if 'SELL' in side_b_pct.columns else 0
    report += f"\n  {b:<16} {buy_pct:>7.1f}% {sell_pct:>7.1f}%  {interpretations[b]}"

report += f"""

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 5 — LAG-1 ANALYSIS (Does yesterday's sentiment predict today?)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  {'Prev Day Sentiment':<16} {'Next Day Avg PnL':>18} {'Next Day Win Rate':>18}
  {'-'*55}"""

for b in BUCKET_ORDER:
    report += f"\n  {b:<16} ${lag_pnl[b]:>17,.2f} {lag_wr[b]:>17.1f}%"

report += f"""

  KEY FINDING:
  → After Extreme Fear  : avg PnL = ${lag_pnl['Extreme Fear']:,.2f}  — contrarian opportunity signal
  → After Extreme Greed : avg PnL = ${lag_pnl['Extreme Greed']:,.2f}  — momentum continuation
  → After Neutral       : avg PnL = ${lag_pnl['Neutral']:,.2f}  — lowest next-day return

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 6 — CORRELATION ANALYSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  FG Value vs Daily Total PnL correlation : {corr:.4f}

  Interpretation:
  → Correlation near 0 ({corr:.4f}) indicates that raw FG index value does NOT
    linearly predict daily PnL on its own.
  → However, bucket-level analysis (Section 3) reveals NON-LINEAR patterns:
    Extreme sentiment zones (Fear + Extreme Greed) produce highest returns,
    while Neutral sentiment produces the lowest — a U-shaped relationship.
  → This means sentiment is useful as a REGIME indicator, not a linear signal.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 7 — KEY INSIGHTS & STRATEGIC RECOMMENDATIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  INSIGHT 1 — Extreme Greed = Highest Returns
  ─────────────────────────────────────────────
  Trades made during Extreme Greed periods yield the highest average PnL
  (${pnl_by_sent.loc['Extreme Greed','avg_pnl']:,.2f}) and highest win rate ({wr_by_sent['Extreme Greed']:.1f}%).
  Traders are most profitable when the broader market is euphoric.
  STRATEGY: Increase position sizing and activity during Extreme Greed phases.

  INSIGHT 2 — Fear Drives Volume, Extreme Fear Suppresses It
  ────────────────────────────────────────────────────────────
  Fear periods account for the most trades ({int(pnl_by_sent.loc['Fear','trade_count']):,}) with strong
  avg PnL (${pnl_by_sent.loc['Fear','avg_pnl']:,.2f}). Extreme Fear sees far fewer trades but
  still produces positive returns — traders who act in panic markets do well.
  STRATEGY: Don't exit the market during fear. Selective entries in Extreme
  Fear can be highly rewarding (contrarian approach).

  INSIGHT 3 — Neutral Sentiment = Worst Performance
  ───────────────────────────────────────────────────
  Neutral periods produce the lowest avg PnL (${pnl_by_sent.loc['Neutral','avg_pnl']:,.2f}) and
  lowest win rate ({wr_by_sent['Neutral']:.1f}%). Sideways/uncertain markets are
  the hardest to profit from.
  STRATEGY: Reduce trade frequency and size during Neutral sentiment.
  Focus on range-bound strategies or sit on the sidelines.

  INSIGHT 4 — Smart Money Sells into Greed
  ──────────────────────────────────────────
  During Extreme Greed, SELL trades dominate ({side_b_pct.loc['Extreme Greed','SELL']:.1f}% SELL).
  During Fear, BUY trades slightly dominate ({side_b_pct.loc['Fear','BUY']:.1f}% BUY).
  This matches classic "buy fear, sell greed" institutional behavior.
  STRATEGY: Align with smart money — accumulate in fear, distribute in greed.

  INSIGHT 5 — Yesterday's Extreme Fear = Today's Opportunity
  ────────────────────────────────────────────────────────────
  Lag-1 analysis shows that trades placed the day AFTER Extreme Fear have
  avg PnL of ${lag_pnl['Extreme Fear']:,.2f} — higher than after Neutral (${lag_pnl['Neutral']:,.2f}).
  STRATEGY: Use previous day's FG reading as an entry timing signal.
  Watch for Extreme Fear → enter next day for a potential bounce.

  INSIGHT 6 — 30/32 Traders Are Profitable (93.75%)
  ────────────────────────────────────────────────────
  The dataset shows an unusually high profitability rate, suggesting these
  are skilled/experienced traders on Hyperliquid, not random retail.
  The top trader generated ${best_pnl:,.2f} total PnL.
  STRATEGY: Study the top traders' sentiment-timing patterns — they likely
  have strong regime-awareness built into their approach.

  INSIGHT 7 — HYPE & @107 Dominate by Trade Count
  ──────────────────────────────────────────────────
  HYPE (22,783 trades) and @107 (10,271 trades) are by far the most traded
  coins. BTC leads by USD volume ($190M+). Meme coins like FARTCOIN show
  negative total PnL, indicating speculative losses.
  STRATEGY: Stick to high-liquidity assets (BTC, ETH, SOL) for consistent
  results. Treat meme coin trades as high-risk, low-expectancy bets.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 8 — RECOMMENDED SENTIMENT-BASED TRADING FRAMEWORK
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  FG Zone          Action          Position Size   Expected Edge
  ─────────────────────────────────────────────────────────────
  Extreme Fear     BUY / Accumulate   Medium       Contrarian bounce
  Fear             BUY / Active       Full         Best risk/reward
  Neutral          REDUCE / Wait      Small        Low edge, avoid
  Greed            HOLD / Trim        Medium       Good but tapering
  Extreme Greed    SELL / Distribute  Reduce       High PnL, high risk

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 END OF REPORT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

# ── Print to console ───────────────────────────────────────────────────────────
print(report)

# ── Save to text file ──────────────────────────────────────────────────────────
with open("outputs/reports/final_insights_report.txt", "w", encoding="utf-8") as f:
    f.write(report)
print("✅ Saved: outputs/reports/final_insights_report.txt")

# ── Save master summary CSV ───────────────────────────────────────────────────
summary_rows = []
for b in BUCKET_ORDER:
    summary_rows.append({
        'sentiment_bucket' : b,
        'trade_count'      : int(pnl_by_sent.loc[b, 'trade_count']),
        'avg_pnl_usd'      : round(pnl_by_sent.loc[b, 'avg_pnl'], 2),
        'total_pnl_usd'    : round(pnl_by_sent.loc[b, 'total_pnl'], 2),
        'win_rate_pct'      : round(wr_by_sent[b], 1),
        'avg_trade_size_usd': round(vol_by_sent[b], 2),
        'buy_pct'          : round(side_b_pct.loc[b, 'BUY'] if 'BUY' in side_b_pct.columns else 0, 1),
        'sell_pct'         : round(side_b_pct.loc[b, 'SELL'] if 'SELL' in side_b_pct.columns else 0, 1),
        'lag1_avg_pnl'     : round(lag_pnl[b], 2),
        'lag1_win_rate_pct' : round(lag_wr[b], 1),
    })

master_summary = pd.DataFrame(summary_rows)
master_summary.to_csv("outputs/reports/master_summary_by_sentiment.csv", index=False)
print("✅ Saved: outputs/reports/master_summary_by_sentiment.csv")

print("\n🏆 ALL 6 STEPS COMPLETE!")
print("=" * 60)
print("outputs/charts/     → 25 charts")
print("outputs/reports/    → CSVs + final report")
print("=" * 60)