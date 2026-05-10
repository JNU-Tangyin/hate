#!/usr/bin/env python3
"""Extract DLinear and NLinear results from result_long_term_forecast.txt"""
import re
import json

results = {}

with open('result_long_term_forecast.txt', 'r') as f:
    lines = f.readlines()

i = 0
while i < len(lines):
    line = lines[i].strip()
    if 'DLinear' in line or 'NLinear' in line:
        # Parse experiment name
        # Format: long_term_forecast_ETTh1_96_96_DLinear_DLinear_ETTh1_...
        parts = line.split('_')

        # Extract dataset - look for data name after pl{X}_
        dataset = None
        for d in ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'traffic', 'exchange', 'Exchange']:
            if d in line:
                dataset = d.lower()
                break

        # Extract pred_len - look for pl{X}
        pred_match = re.search(r'pl(\d+)', line)
        pred_len = int(pred_match.group(1)) if pred_match else None

        # Determine model type
        model = None
        if '_NLinear_NLinear_' in line or line.count('NLinear') >= 2:
            model = 'NLinear'
        elif '_DLinear_DLinear_' in line or line.count('DLinear') >= 2:
            model = 'DLinear'

        # Check next line for metrics
        if i + 1 < len(lines) and model and dataset and pred_len:
            metrics_line = lines[i + 1].strip()
            mse_match = re.search(r'mse:([\d.]+)', metrics_line)
            mae_match = re.search(r'mae:([\d.]+)', metrics_line)

            if mse_match and mae_match:
                key = f"{dataset}_{model}_{pred_len}"
                results[key] = {
                    'mse': float(mse_match.group(1)),
                    'mae': float(mae_match.group(1))
                }
    i += 1

# Save results
with open('baseline_results_from_txt.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"Total results extracted: {len(results)}")

# Print summary
print("\n=== Summary ===")
datasets = ['etth1', 'etth2', 'ettm1', 'ettm2', 'weather', 'traffic', 'exchange']
models = ['DLinear', 'NLinear']
pred_lens = [48, 96, 192, 336, 720]

for dataset in datasets:
    print(f"\n{dataset.upper()}:")
    for model in models:
        vals = []
        for pred in pred_lens:
            key = f"{dataset}_{model}_{pred}"
            if key in results:
                vals.append(f"{pred}:{results[key]['mse']:.3f}")
        if vals:
            print(f"  {model}: {', '.join(vals)}")

# Print missing
print("\n=== Missing ===")
for dataset in datasets:
    for model in models:
        for pred in pred_lens:
            key = f"{dataset}_{model}_{pred}"
            if key not in results:
                print(f"Missing: {key}")
