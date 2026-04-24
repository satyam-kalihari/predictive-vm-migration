# analyze_results.py — enhanced diagnostics and comparison plots
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'results'
GRAPHS_DIR = RESULTS_DIR / 'graphs'
os.makedirs(GRAPHS_DIR, exist_ok=True)

print('Loading simulation CSVs...')
try:
    df_v = pd.read_csv(RESULTS_DIR / 'training_data.csv')
    df_p = pd.read_csv(RESULTS_DIR / 'predictive_run.csv')
except FileNotFoundError as e:
    print(f'ERROR: {e}')
    print('Make sure both simulations have run and saved their CSV files.')
    sys.exit(1)

df_v.columns = df_v.columns.str.strip()
df_p.columns = df_p.columns.str.strip()

print('\n' + '=' * 60)
print('  DATA SANITY CHECK')
print('=' * 60)
for name, df in [('Vanilla', df_v), ('Predictive', df_p)]:
    print(f'\n  [{name}]')
    print(f'    Rows         : {len(df):,}')
    print(f'    Columns      : {list(df.columns)}')
    if 'cpu_util' in df.columns:
        print(f'    CPU min/max  : {df["cpu_util"].min():.1f}% / {df["cpu_util"].max():.1f}%')
        print(f'    CPU mean     : {df["cpu_util"].mean():.1f}%')
        print(f'    Rows CPU>50% : {(df["cpu_util"] > 50).sum():,}')
        print(f'    Rows CPU>80% : {(df["cpu_util"] > 80).sum():,}')
        print(f'    Rows CPU>90% : {(df["cpu_util"] > 90).sum():,}')
    if 'is_overloaded' in df.columns:
        print(f'    is_overloaded=1 : {(df["is_overloaded"] == 1).sum():,}')
print()

if len(df_v) < 100:
    print('  WARNING: Vanilla CSV has fewer than 100 rows.')
if len(df_p) < 100:
    print('  WARNING: Predictive CSV has fewer than 100 rows.')
if 'cpu_util' in df_v.columns and df_v['cpu_util'].max() < 30:
    print('  WARNING: Max CPU is below 30%. Hosts may not be stressed enough.')

sla_v = int((df_v['cpu_util'] > 90).sum())
sla_p = int((df_p['cpu_util'] > 90).sum())
sla_improvement = ((sla_v - sla_p) / sla_v * 100) if sla_v > 0 else 0.0

overload_v = int((df_v['is_overloaded'] == 1).sum()) if 'is_overloaded' in df_v.columns else sla_v
overload_p = int((df_p['is_overloaded'] == 1).sum()) if 'is_overloaded' in df_p.columns else sla_p

avg_cpu_v = df_v['cpu_util'].mean()
avg_cpu_p = df_p['cpu_util'].mean()
cpu_improvement = ((avg_cpu_v - avg_cpu_p) / avg_cpu_v * 100) if avg_cpu_v > 0 else 0.0

print('=' * 60)
print('  COMPUTED METRICS')
print('=' * 60)
print(f'  SLA Violations  - Vanilla: {sla_v:,}  |  Predictive: {sla_p:,}  |  Improvement: {sla_improvement:.1f}%')
print(f'  Overload Events - Vanilla: {overload_v:,}  |  Predictive: {overload_p:,}')
print(f'  Avg CPU         - Vanilla: {avg_cpu_v:.1f}%  |  Predictive: {avg_cpu_p:.1f}%  |  Improvement: {cpu_improvement:.1f}%')

if len(df_v) >= 10 and len(df_p) >= 10:
    sample_size = min(500, len(df_v), len(df_p))
    f_stat, p_value = stats.f_oneway(
        df_v['cpu_util'].sample(sample_size, random_state=42),
        df_p['cpu_util'].sample(sample_size, random_state=42)
    )
    sig = 'YES (p < 0.05)' if p_value < 0.05 else 'NO (p >= 0.05)'
    print(f'  ANOVA F-stat    : {f_stat:.2f}  |  p-value: {p_value:.6f}  |  Significant: {sig}')
else:
    f_stat, p_value = 0, 1
    print('  ANOVA: Not enough data for test.')
print()

print('Generating Graph 1: CPU utilization over time...')
fig, ax = plt.subplots(figsize=(14, 5))
ts_v = df_v.groupby('timestamp')['cpu_util'].mean()
ts_p = df_p.groupby('timestamp')['cpu_util'].mean()
ax.plot(ts_v.index, ts_v.values, color='#e74c3c', alpha=0.85, linewidth=1.5, label='Vanilla (Reactive)', zorder=3)
ax.plot(ts_p.index, ts_p.values, color='#27ae60', alpha=0.85, linewidth=1.5, label='Predictive (ML)', zorder=3)
ax.axhline(y=90, color='#2c3e50', linestyle='--', linewidth=1.2, alpha=0.7, label='SLA Violation Threshold (90%)', zorder=2)
ax.fill_between(ts_v.index, ts_v.values, alpha=0.15, color='#e74c3c')
ax.fill_between(ts_p.index, ts_p.values, alpha=0.15, color='#27ae60')
ax.set_xlabel('Simulation Time (seconds)', fontsize=12)
ax.set_ylabel('Average CPU Utilization (%)', fontsize=12)
ax.set_title('CPU Utilization: Vanilla vs. Predictive Migration Policy', fontsize=14, fontweight='bold')
ax.set_ylim(0, 105)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.fill_between(ts_v.index, 90, ts_v.values.clip(min=90), alpha=0.3, color='red', label='_nolegend_')
plt.tight_layout()
plt.savefig(GRAPHS_DIR / 'cpu_utilization_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved: cpu_utilization_comparison.png')

print('Generating Graph 2: SLA violations bar chart...')
fig, ax = plt.subplots(figsize=(8, 5))
bar_vals = [sla_v, sla_p]
bar_cols = ['#e74c3c', '#27ae60']
bar_lbls = ['Vanilla Policy\n(Reactive)', 'Predictive Policy\n(ML-Powered)']
bars = ax.bar(bar_lbls, bar_vals, color=bar_cols, width=0.45, edgecolor='white', linewidth=1.2)
for bar, val in zip(bars, bar_vals):
    y_text = bar.get_height() + (max(bar_vals) * 0.01 if max(bar_vals) > 0 else 0.2)
    ax.text(bar.get_x() + bar.get_width() / 2, y_text, f'{val:,}', ha='center', va='bottom', fontsize=13, fontweight='bold')
if sla_v > 0:
    ax.text(
        0.5,
        0.92,
        f'▼ {sla_improvement:.1f}% fewer violations with ML prediction',
        transform=ax.transAxes,
        ha='center',
        fontsize=11,
        color='#27ae60',
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#eafaf1', edgecolor='#27ae60')
    )
ax.set_ylabel('Number of SLA Violations (CPU > 90%)', fontsize=12)
ax.set_title('SLA Violations: Vanilla vs Predictive Policy', fontsize=14, fontweight='bold')
ax.set_ylim(0, max(bar_vals) * 1.25 if max(bar_vals) > 0 else 10)
ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(GRAPHS_DIR / 'sla_violations_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved: sla_violations_comparison.png')

print('Generating Graph 3: RAM utilization distribution...')
fig, ax = plt.subplots(figsize=(10, 5))
bins = np.linspace(0, 100, 51)
ax.hist(df_v['ram_util'], bins=bins, alpha=0.6, color='#e74c3c', label='Vanilla')
ax.hist(df_p['ram_util'], bins=bins, alpha=0.6, color='#27ae60', label='Predictive')
ax.axvline(x=80, color='#2c3e50', linestyle='--', linewidth=1.2, alpha=0.7, label='Overload Threshold (80%)')
ax.set_xlabel('RAM Utilization (%)', fontsize=12)
ax.set_ylabel('Frequency (host readings)', fontsize=12)
ax.set_title('RAM Utilization Distribution', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(GRAPHS_DIR / 'ram_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved: ram_distribution.png')

print('Generating Graph 4: Overload events over time...')
fig, ax = plt.subplots(figsize=(14, 5))
bin_size = 50
df_v['time_bin'] = (df_v['timestamp'] // bin_size) * bin_size
df_p['time_bin'] = (df_p['timestamp'] // bin_size) * bin_size
ov_v = df_v[df_v['is_overloaded'] == 1].groupby('time_bin').size()
ov_p = df_p[df_p['is_overloaded'] == 1].groupby('time_bin').size()
ax.bar(ov_v.index - bin_size * 0.2, ov_v.values, width=bin_size * 0.4, color='#e74c3c', alpha=0.85, label='Vanilla (Reactive)')
ax.bar(ov_p.index + bin_size * 0.2, ov_p.values, width=bin_size * 0.4, color='#27ae60', alpha=0.85, label='Predictive (ML)')
ax.set_xlabel('Simulation Time Window (seconds)', fontsize=12)
ax.set_ylabel('Number of Overload Events', fontsize=12)
ax.set_title('Overload Events per Time Window: Vanilla vs Predictive', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(GRAPHS_DIR / 'overload_events_timeline.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved: overload_events_timeline.png')

print()
print('=' * 60)
print('  FINAL RESULTS SUMMARY')
print('=' * 60)
print(f"  {'Metric':<30} {'Vanilla':>10} {'Predictive':>12} {'Improvement':>14}")
print('  ' + '-' * 66)
print(f"  {'SLA Violations (CPU>90%)':<30} {sla_v:>10,} {sla_p:>12,} {sla_improvement:>13.1f}%")
print(f"  {'Overload Events':<30} {overload_v:>10,} {overload_p:>12,}")
print(f"  {'Avg CPU Utilization':<30} {avg_cpu_v:>9.1f}% {avg_cpu_p:>11.1f}% {cpu_improvement:>13.1f}%")
print(f"  {'ANOVA F-statistic':<30} {f_stat:>10.2f} {'—':>12} {'p=' + str(round(p_value, 4)):>14}")
print()
print('  Graphs saved to:', GRAPHS_DIR)
print('=' * 60)
