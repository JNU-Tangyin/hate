#!/usr/bin/env python3
"""
Ablation study for frequency detection mechanisms.
Compare: dynamic periods (default HATE) vs fixed periods vs learnable-only (no E_dyn).
"""
import subprocess
import json
import re
from pathlib import Path

DATASETS = {
    'ETTh1': {'data': 'ETTh1', 'root_path': './dataset/ETT-small', 'data_path': 'ETTh1.csv'},
    'ETTh2': {'data': 'ETTh2', 'root_path': './dataset/ETT-small', 'data_path': 'ETTh2.csv'},
    'ETTm1': {'data': 'ETTm1', 'root_path': './dataset/ETT-small', 'data_path': 'ETTm1.csv'},
    'ETTm2': {'data': 'ETTm2', 'root_path': './dataset/ETT-small', 'data_path': 'ETTm2.csv'},
}
PRED_LENS = [96, 192, 336]
MODELS = ['Autoformer', 'FEDformer', 'Transformer']

CONFIGS = {
    'dynamic': {
        'desc': 'HATE with dynamic period detection (default)',
        'extra_args': [],
    },
    'fixed_24_168': {
        'desc': 'HATE with fixed daily+weekly periods',
        'extra_args': ['--fixed_periods', '24,168,12'],
    },
    'learnable_only': {
        'desc': 'HATE without periodic encoding (E_learn + E_pos only)',
        'extra_args': ['--disable_periodic_encoding'],
    },
}


def run_experiment(model, ds_key, pred_len, config_key):
    ds = DATASETS[ds_key]
    cfg = CONFIGS[config_key]
    cmd = [
        'python3', '-u', 'run.py',
        '--is_training', '1',
        '--task_name', 'long_term_forecast',
        '--model_id', f'{ds_key}_96_{pred_len}_ablfreq_{config_key}',
        '--model', model,
        '--data', ds['data'],
        '--root_path', ds['root_path'],
        '--data_path', ds['data_path'],
        '--features', 'S',
        '--seq_len', '96',
        '--label_len', '48',
        '--pred_len', str(pred_len),
        '--enc_in', '1', '--dec_in', '1', '--c_out', '1',
        '--e_layers', '1', '--d_layers', '1',
        '--d_model', '512', '--d_ff', '2048',
        '--dropout', '0.1',
        '--batch_size', '32',
        '--train_epochs', '10',
        '--patience', '3',
        '--learning_rate', '0.0001',
        '--embed', 'cftode',
        '--itr', '1',
        '--des', f'ablfreq_{config_key}',
    ] + cfg['extra_args']

    tag = f"{model}/{ds_key}/pl{pred_len}/{config_key}"
    print(f"[RUN] {tag}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if result.returncode == 0:
            print(f"  OK")
            return True
        else:
            print(f"  FAIL: {result.stderr[-300:]}")
            return False
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT")
        return False


def collect_results():
    results_file = Path('result_long_term_forecast.txt')
    if not results_file.exists():
        return {}
    results = {}
    lines = results_file.read_text().splitlines()
    for i, line in enumerate(lines):
        if 'ablfreq_' not in line:
            continue
        if i + 1 < len(lines):
            m_mse = re.search(r'mse:([\d.]+)', lines[i + 1])
            m_mae = re.search(r'mae:([\d.]+)', lines[i + 1])
            if m_mse and m_mae:
                results[line.strip()] = {
                    'mse': float(m_mse.group(1)),
                    'mae': float(m_mae.group(1)),
                }
    return results


def main():
    total = len(MODELS) * len(DATASETS) * len(PRED_LENS) * len(CONFIGS)
    print(f"Frequency Detection Ablation — {total} experiments")
    ok, fail = 0, 0
    for model in MODELS:
        for ds in DATASETS:
            for pl in PRED_LENS:
                for ck in CONFIGS:
                    if run_experiment(model, ds, pl, ck):
                        ok += 1
                    else:
                        fail += 1
    print(f"\nDone: {ok} ok, {fail} failed / {total}")
    results = collect_results()
    with open('ablation_freq_detection_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} results to ablation_freq_detection_results.json")


if __name__ == '__main__':
    main()
