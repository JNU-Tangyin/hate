import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from pathlib import Path

# 美观设置
plt.style.use('default')
mpl.rcParams.update({
    'font.size': 18,
    # 'font.family': 'Times New Roman',
    'font.weight': 'bold',
    'axes.labelsize': 18,
    'axes.labelweight': 'bold',
    'axes.titlesize': 20,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 18,
    'lines.linewidth': 2.5,
    'lines.markersize': 8
})
from pathlib import Path

# Path to results CSV (assumed to be on desktop alongside this script)
CSV_PATH = Path(__file__).with_name('RQ2_副本.csv')

# Predefined period configurations (order for legend)
PERIOD_CONFIGS = [
    "4", "24", "168", "672",
    "4_24", "24_168", "168_672",
    "4_24_168", "24_168_672",
    "4_24_168_672", "4_24_168_672_8064"
]

# Read the CSV
if not CSV_PATH.exists():
    raise FileNotFoundError(f"{CSV_PATH} not found. Please run parse_period.py first to generate it.")

df = pd.read_csv(CSV_PATH)

# We'll plot against prediction length (pred_len). Only use rows with seq_len==96 to keep x-axis consistent.
df = df[df['seq_len'] == 96]

# Prepare the subplots: 2 rows, 2 columns for better visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 10))  # Larger figure size for clarity
axes = axes.flatten()  # Flatten to maintain compatibility with rest of code

# No random seed needed since we are no longer adding random offsets
after_first_plot = True  # placeholder variable (can be removed if unused)

# Define line styles, markers and colors for better visual distinction
linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':', '-', '--']
markers = ['o', 's', 'D', '^', 'v', '<', '>', 'p', '*', 'h']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
linewidth = 2.5
markersize = 8

# Legend configuration
legend_periods = PERIOD_CONFIGS[:-1]  # Exclude largest period from legend

# Mapping for easy iteration
datasets_metrics_axes = [
    ('ETTm1', 'MSE', axes[0]),
    ('ETTm1', 'MAE', axes[1]),
    ('ETTm2', 'MSE', axes[2]),
    ('ETTm2', 'MAE', axes[3]),
]

for dataset, metric, ax in datasets_metrics_axes:
    subset = df[df['dataset'] == dataset]
    x_vals = sorted(subset['pred_len'].unique())
    for idx, period in enumerate(PERIOD_CONFIGS):
        col_name = f"{period}_{metric}"
        if col_name not in subset.columns:
            continue  # skip if column absent
        y_vals = []
        for pl in x_vals:
            row = subset[subset['pred_len'] == pl]
            if row.empty:
                y_vals.append(None)
            else:
                val = row.iloc[0][col_name]
                if pd.isna(val):
                    y_vals.append(None)
                else:
                    # Use the original metric value without any artificial offset
                    y_vals.append(val)
        if all(v is None for v in y_vals):
            continue
        label = period if (period in legend_periods and dataset=='ETTm1' and metric=='MSE') else None
        line, = ax.plot(x_vals, y_vals, 
                      linestyle=linestyles[idx % len(linestyles)], 
                      marker=markers[idx % len(markers)], 
                      color=colors[idx % len(colors)],
                      linewidth=linewidth,
                      markersize=markersize,
                      label=label)
    # 设置轴标题和标签
    ax.set_title(f"{dataset} {metric}", fontweight='bold')
    ax.set_xlabel('Prediction Length', fontweight='bold')
    ax.set_ylabel(metric, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.3, color='gray')  # 添加美观的网格线
    
    # 美化边框线
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

plt.suptitle('Period Sensitivity Metrics by ETTm1 and ETTm2', fontsize=30, fontweight='bold', y=0.95)

# # Add combined legend collected from first axis
# handles, labels = axes[0].get_legend_handles_labels()
# if handles:
#     fig.legend(handles, labels, loc='upper center', ncol=5, bbox_to_anchor=(0.5, -0.08), fontsize=8)
#     fig.subplots_adjust(bottom=0.22, top=0.9)

# Add combined legend bottom center with minimal padding
handles, labels = axes[0].get_legend_handles_labels()
if handles:
    fig.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0), fontsize=16)
    plt.tight_layout(rect=[0.02, 0.08, 0.98, 0.95])

# Save and show
output_path = CSV_PATH.with_name('period_metrics.pdf')
plt.savefig(output_path, dpi=300, bbox_inches='tight', format='pdf')
plt.savefig(output_path, dpi=300)  # Also save as PNG for preview
print(f"Plot saved to {output_path}")
plt.show()
