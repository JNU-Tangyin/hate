#!/usr/bin/env python3
"""
P1-4: Dimension & K Sensitivity Analysis for HATE.

Group 1 (dimension ratio): Informer + Nonstationary_Transformer × ETTh2 + ETTm1
Group 2 (K_dyn):          Transformer + iTransformer × weather + exchange
Group 3 (K_learn):        Transformer + iTransformer × weather + exchange

All pred_lens: 96, 192, 336

Outputs:
  ablation_dim_k_results.json   — raw results
  ablation_dim_k_summary.json   — aggregated for paper tables
"""
import subprocess
import json
import re
import os
import sys
from pathlib import Path
from datetime import datetime

PYTHON = sys.executable

PRED_LENS = [96, 192, 336]
RESULTS_FILE = 'result_long_term_forecast.txt'

# ---------------------------------------------------------------------------
# Dataset definitions
# ---------------------------------------------------------------------------
ALL_DATASETS = {
    'ETTh2':  {'data': 'ETTh2',  'root_path': './dataset/ETT-small', 'data_path': 'ETTh2.csv'},
    'ETTm1':  {'data': 'ETTm1',  'root_path': './dataset/ETT-small', 'data_path': 'ETTm1.csv'},
    'weather': {'data': 'weather', 'root_path': './dataset/', 'data_path': 'weather.csv'},
    'exchange': {'data': 'exchange', 'root_path': './dataset/', 'data_path': 'exchange.csv'},
}

# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------
DIM_CONFIGS = {
    'dim_default':     {'desc': 'Default (192,192,128)',     'args': []},
    'dim_learn_heavy': {'desc': 'Learn-heavy (128,256,128)', 'args': ['--d_dyn', '128', '--d_learn', '256', '--d_pos', '128']},
    'dim_dyn_heavy':   {'desc': 'Dyn-heavy (256,128,128)',   'args': ['--d_dyn', '256', '--d_learn', '128', '--d_pos', '128']},
}

K_DYN_CONFIGS = {
    'kdyn_2': {'desc': 'K_dyn=2',           'args': ['--k_dyn', '2']},
    'kdyn_3': {'desc': 'K_dyn=3 (default)', 'args': ['--k_dyn', '3']},
    'kdyn_5': {'desc': 'K_dyn=5',           'args': ['--k_dyn', '5']},
}

K_LEARN_CONFIGS = {
    'klearn_4':  {'desc': 'K_learn=4',            'args': ['--k_learn', '4']},
    'klearn_8':  {'desc': 'K_learn=8 (default)',  'args': ['--k_learn', '8']},
    'klearn_12': {'desc': 'K_learn=12',           'args': ['--k_learn', '12']},
}

# ---------------------------------------------------------------------------
# Experiment groups: (config_type, configs_dict, models, datasets)
# ---------------------------------------------------------------------------
RUN_GROUPS = [
    ('dim',    DIM_CONFIGS,     ['Informer', 'Nonstationary_Transformer'], ['ETTh2', 'ETTm1']),
    ('kdyn',   K_DYN_CONFIGS,   ['Transformer', 'iTransformer'],           ['weather', 'exchange']),
    ('klearn', K_LEARN_CONFIGS, ['Transformer', 'iTransformer'],           ['weather', 'exchange']),
]

# ---------------------------------------------------------------------------
def base_cmd(model, ds_key, pred_len, tag_suffix):
    ds = ALL_DATASETS[ds_key]
    # weather/exchange use --data 'custom', ETT use 'ETTh2' / 'ETTm1'
    data_flag = 'custom' if ds_key in ('weather', 'exchange') else ds['data']
    return [
        PYTHON, '-u', 'run.py',
        '--is_training', '1',
        '--task_name', 'long_term_forecast',
        '--model_id', f'{ds_key}_96_{pred_len}_{tag_suffix}',
        '--model', model,
        '--data', data_flag,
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
    ]


def check_done(tag_pattern):
    p = Path(RESULTS_FILE)
    if not p.exists():
        return False
    return tag_pattern in p.read_text()


def run_one(model, ds_key, pred_len, config_key, extra_args):
    tag_suffix = f'{config_key}'
    tag = f"{model}/{ds_key}/pl{pred_len}/{tag_suffix}"
    pattern = f"{ds_key}_96_{pred_len}_{tag_suffix}_{model}"

    if check_done(pattern):
        return tag, 'SKIP'

    cmd = base_cmd(model, ds_key, pred_len, tag_suffix)
    cmd.extend(['--des', tag_suffix])
    cmd.extend(extra_args)

    print(f"[RUN] {tag}", flush=True)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode == 0:
            print(f"  OK", flush=True)
            return tag, 'OK'
        else:
            err = result.stderr[-200:] if result.stderr else 'no stderr'
            print(f"  FAIL: {err[:150]}", flush=True)
            return tag, 'FAIL'
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT", flush=True)
        return tag, 'TIMEOUT'


def collect_results():
    p = Path(RESULTS_FILE)
    if not p.exists():
        return {}
    results = {}
    lines = p.read_text().splitlines()
    for i, line in enumerate(lines):
        if i + 1 < len(lines):
            m_mse = re.search(r'mse:([\d.]+)', lines[i + 1])
            m_mae = re.search(r'mae:([\d.]+)', lines[i + 1])
            if m_mse and m_mae:
                results[line.strip()] = {
                    'mse': float(m_mse.group(1)),
                    'mae': float(m_mae.group(1)),
                }
    return results


def generate_summary(raw_results):
    """Paper-ready summary tables, per group."""
    summary = {
        'dimension': {},
        'k_dyn': {},
        'k_learn': {},
        'generated_at': datetime.now().isoformat(),
    }

    for cfg_type, configs, models, datasets in RUN_GROUPS:
        agg = {}
        # Global average per config
        for ck in configs:
            matches = {k: v for k, v in raw_results.items() if ck in k}
            if not matches:
                continue
            mse_vals = [v['mse'] for v in matches.values()]
            mae_vals = [v['mae'] for v in matches.values()]
            agg[ck] = {
                'desc': configs[ck]['desc'],
                'n': len(matches),
                'avg_mse': round(sum(mse_vals) / len(mse_vals), 6),
                'avg_mae': round(sum(mae_vals) / len(mae_vals), 6),
                'min_mse': round(min(mse_vals), 6),
                'max_mse': round(max(mse_vals), 6),
            }
        # Per-model/dataset breakdown
        for model in models:
            for ds in datasets:
                key = f'{model}/{ds}'
                agg[key] = {}
                for ck in configs:
                    matches = {k: v for k, v in raw_results.items() if ck in k and model in k and ds in k}
                    if not matches:
                        continue
                    mse_vals = [v['mse'] for v in matches.values()]
                    mae_vals = [v['mae'] for v in matches.values()]
                    agg[key][ck] = {
                        'desc': configs[ck]['desc'],
                        'avg_mse': round(sum(mse_vals) / len(mse_vals), 6),
                        'avg_mae': round(sum(mae_vals) / len(mae_vals), 6),
                        'n': len(matches),
                    }
        summary[cfg_type] = agg

    return summary


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    total = 0
    for _, configs, models, datasets in RUN_GROUPS:
        total += len(models) * len(datasets) * len(PRED_LENS) * len(configs)
    print(f"P1-4 Dimension & K Sensitivity — {total} experiments", flush=True)
    for cfg_type, configs, models, datasets in RUN_GROUPS:
        n = len(models) * len(datasets) * len(PRED_LENS) * len(configs)
        print(f"  [{cfg_type}] {n} exps: {models} × {datasets} × {list(configs.keys())}", flush=True)
    print()

    ok, fail, skip = 0, 0, 0
    for cfg_type, configs, models, datasets in RUN_GROUPS:
        for model in models:
            for ds in datasets:
                for pl in PRED_LENS:
                    for ck, cfg in configs.items():
                        status = run_one(model, ds, pl, ck, cfg['args'])
                        if status[1] == 'OK':
                            ok += 1
                        elif status[1] == 'SKIP':
                            skip += 1
                        else:
                            fail += 1

    print(f"\nDone: {ok} OK, {skip} skipped, {fail} failed / {total}", flush=True)

    raw = collect_results()
    with open('ablation_dim_k_results.json', 'w') as f:
        json.dump(raw, f, indent=2)
    print(f"Raw results: {len(raw)} entries → ablation_dim_k_results.json", flush=True)

    summary = generate_summary(raw)
    with open('ablation_dim_k_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print("Summary → ablation_dim_k_summary.json", flush=True)

    # Paper-ready printout
    titles = {
        'dim': ('Dimension Ratio Sensitivity', ['ETTh2', 'ETTm1'], ['Informer', 'Nonstationary_Transformer']),
        'kdyn': ('K_dyn Sensitivity', ['weather', 'exchange'], ['Transformer', 'iTransformer']),
        'klearn': ('K_learn Sensitivity', ['weather', 'exchange'], ['Transformer', 'iTransformer']),
    }
    print("\n" + "=" * 60)
    print("PAPER-READY SUMMARY")
    print("=" * 60)
    for cfg_type, (title, datasets, models) in titles.items():
        print(f"\n--- {title} ---")
        print(f"    Datasets: {datasets}, Models: {models}")
        agg = summary[cfg_type]
        for ck in [k for k in agg if '/' not in k]:
            if ck in agg:
                v = agg[ck]
                print(f"  {v['desc']}: MSE={v['avg_mse']:.4f} MAE={v['avg_mae']:.4f} (n={v['n']})")
        for key in sorted(agg):
            if '/' in key:
                print(f"    {key}:")
                for ck, v in agg[key].items():
                    print(f"      {v['desc']}: MSE={v['avg_mse']:.4f} MAE={v['avg_mae']:.4f}")


if __name__ == '__main__':
    main()
