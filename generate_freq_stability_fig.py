#!/usr/bin/env python3
"""
Generate frequency detection stability figure for the paper.
Analyzes how top-3 dominant frequencies change across different input window lengths.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq

WINDOW_SIZES = [48, 96, 192, 336]
K_DYN = 3  # top-3 frequencies

def detect_dominant_freqs(data, k=K_DYN):
    """Detect top-k dominant frequencies from a 1D signal using periodogram."""
    spectrum = np.abs(rfft(data)) ** 2
    # Skip DC component
    spectrum[0] = 0
    freqs = rfftfreq(len(data))
    top_k_idx = np.argsort(spectrum)[-k:][::-1]
    return sorted(freqs[top_k_idx])

def analyze_stability(series, window_sizes, k=K_DYN, n_windows=50):
    """Slide windows of different sizes and collect detected frequencies."""
    results = {}
    for ws in window_sizes:
        all_freqs = []
        step = max(1, (len(series) - ws) // n_windows)
        for start in range(0, len(series) - ws, step):
            segment = series[start:start + ws]
            freqs = detect_dominant_freqs(segment, k)
            all_freqs.append(freqs)
        results[ws] = np.array(all_freqs)  # [n_windows, k]
    return results

def compute_cv(results):
    """Compute coefficient of variation for each frequency rank across windows."""
    cv_data = {}
    for ws, freqs in results.items():
        cvs = []
        for rank in range(freqs.shape[1]):
            col = freqs[:, rank]
            if np.mean(col) > 0:
                cvs.append(np.std(col) / np.mean(col))
            else:
                cvs.append(0)
        cv_data[ws] = cvs
    return cv_data

def main():
    # Load ETTm2 dataset
    df = pd.read_csv('./dataset/ETT-small/ETTm2.csv')
    series = df['OT'].values

    results = analyze_stability(series, WINDOW_SIZES)
    cv_data = compute_cv(results)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Left: Detected frequencies across window sizes (box plot)
    ax = axes[0]
    positions = []
    data_to_plot = []
    labels = []
    colors = ['#4C72B0', '#DD8452', '#55A868']
    for wi, ws in enumerate(WINDOW_SIZES):
        freqs = results[ws]
        for rank in range(K_DYN):
            data_to_plot.append(freqs[:, rank])
            positions.append(wi * (K_DYN + 1) + rank)
            labels.append(f'T={ws}\nf{rank+1}' if rank == 1 else '')

    bp = ax.boxplot(data_to_plot, positions=positions, widths=0.6, patch_artist=True)
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(colors[i % K_DYN])
        patch.set_alpha(0.7)

    # Custom x-ticks
    tick_positions = [wi * (K_DYN + 1) + 1 for wi in range(len(WINDOW_SIZES))]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([f'T={ws}' for ws in WINDOW_SIZES])
    ax.set_ylabel('Normalized Frequency')
    ax.set_title('(a) Detected Dominant Frequencies')

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[i], alpha=0.7, label=f'Rank {i+1}') for i in range(K_DYN)]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    # Right: Coefficient of variation
    ax = axes[1]
    x = np.arange(len(WINDOW_SIZES))
    width = 0.25
    for rank in range(K_DYN):
        cvs = [cv_data[ws][rank] for ws in WINDOW_SIZES]
        ax.bar(x + rank * width, cvs, width, label=f'Rank {rank+1}', color=colors[rank], alpha=0.7)

    ax.axhline(y=0.15, color='red', linestyle='--', linewidth=1, label='CV = 0.15 threshold')
    ax.set_xticks(x + width)
    ax.set_xticklabels([f'T={ws}' for ws in WINDOW_SIZES])
    ax.set_ylabel('Coefficient of Variation')
    ax.set_title('(b) Frequency Detection Stability')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('freq_stability.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('freq_stability.png', dpi=150, bbox_inches='tight')
    print(f'Saved freq_stability.pdf and freq_stability.png')

    # Print summary
    print('\nCoefficient of Variation Summary:')
    for ws in WINDOW_SIZES:
        cvs = cv_data[ws]
        print(f'  T={ws}: CV = [{", ".join(f"{c:.3f}" for c in cvs)}], max={max(cvs):.3f}')

if __name__ == '__main__':
    main()
