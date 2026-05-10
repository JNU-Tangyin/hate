#!/usr/bin/env python3
"""Collect all DLinear and NLinear baseline results"""
import os
import numpy as np
from pathlib import Path
import re
import json

results_dir = Path('./results')

# Collect all DLinear and NLinear results
results = {}

# Load existing results if available
if os.path.exists('baseline_results.json'):
    with open('baseline_results.json', 'r') as f:
        results = json.load(f)
    print(f"Loaded {len(results)} existing results")

for result_dir in results_dir.glob('*_DLinear_*') :
    metrics_file = result_dir / 'metrics.npy'
    if metrics_file.exists():
        try:
            metrics = np.load(metrics_file)
            name = result_dir.name

            # Extract dataset
            dataset = None
            for d in ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'traffic', 'exchange', 'Exchange']:
                if d in name:
                    dataset = d.lower()
                    break

            # Extract pred_len using regex
            pred_match = re.search(r'pl(\d+)', name)
            pred_len = int(pred_match.group(1)) if pred_match else None

            if dataset and pred_len:
                key = f"{dataset}_DLinear_{pred_len}"
                # metrics: [MAE, MSE, ...]
                results[key] = {
                    'mse': float(metrics[1]),
                    'mae': float(metrics[0])
                }
        except Exception as e:
            print(f"Error reading {result_dir}: {e}")

for result_dir in results_dir.glob('*_NLinear_*'):
    metrics_file = result_dir / 'metrics.npy'
    if metrics_file.exists():
        try:
            metrics = np.load(metrics_file)
            name = result_dir.name

            # Extract dataset
            dataset = None
            for d in ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'traffic', 'exchange', 'Exchange']:
                if d in name:
                    dataset = d.lower()
                    break

            # Extract pred_len using regex
            pred_match = re.search(r'pl(\d+)', name)
            pred_len = int(pred_match.group(1)) if pred_match else None

            if dataset and pred_len:
                key = f"{dataset}_NLinear_{pred_len}"
                results[key] = {
                    'mse': float(metrics[1]),
                    'mae': float(metrics[0])
                }
        except Exception as e:
            print(f"Error reading {result_dir}: {e}")

for result_dir in results_dir.glob('long_term_forecast_*_NLinear_*'):
    metrics_file = result_dir / 'metrics.npy'
    if metrics_file.exists():
        try:
            metrics = np.load(metrics_file)
            parts = result_dir.name.split('_')
            dataset = None
            pred_len = None
            for i, p in enumerate(parts):
                if p in ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'traffic', 'exchange']:
                    dataset = p
                if p == 'pl':
                    pred_len = int(parts[i+1])

            if dataset and pred_len:
                key = f"{dataset}_NLinear_{pred_len}"
                results[key] = {
                    'mse': float(metrics[1]),
                    'mae': float(metrics[0])
                }
        except Exception as e:
            print(f"Error reading {result_dir}: {e}")

# Print results
print("=== Baseline Results Summary ===\n")

for dataset in ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'traffic', 'exchange']:
    print(f"\n{dataset}:")
    for model in ['DLinear', 'NLinear']:
        print(f"  {model}:")
        for pred in [48, 96, 192, 336, 720]:
            key = f"{dataset}_{model}_{pred}"
            if key in results:
                r = results[key]
                print(f"    pred={pred}: MSE={r['mse']:.4f}, MAE={r['mae']:.4f}")

# Save to file
import json
with open('baseline_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("\n\nResults saved to baseline_results.json")
