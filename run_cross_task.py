#!/usr/bin/env python3
"""
P0-1: Cross-Task Generalization of HATE.
Compares timeF (baseline) vs cftode (HATE) on:
  1. Classification — 5 UEA datasets (Accuracy)
  2. Anomaly Detection — SMD, MSL, SMAP (F1-score)

Model: 6 models (Transformer, Autoformer, FEDformer, Nonstationary_Transformer, Informer, iTransformer)
Embed: timeF vs cftode

Outputs paper-ready JSON:
  - cross_task_results.json  (raw data)
  - cross_task_summary.json  (aggregated for tables)
"""
import subprocess
import json
import re
import os
import sys
from pathlib import Path
from datetime import datetime

PYTHON = sys.executable

# ---------------------------------------------------------------------------
# Task 1: Classification — 5 representative UEA datasets
# ---------------------------------------------------------------------------
UEA_DATASETS = [
    'EthanolConcentration',   # 1751 timesteps, 4 classes, chemical
    'FaceDetection',          # 62 timesteps, 2 classes, image
    'Heartbeat',              # 405 timesteps, 2 classes, medical audio
    'JapaneseVowels',         # 29 timesteps, 9 classes, speech
    'PEMS-SF',                # 144 timesteps, 7 classes, traffic
]

# ---------------------------------------------------------------------------
# Task 2: Anomaly Detection — 3 standard datasets
# ---------------------------------------------------------------------------
ANOMALY_DATASETS = {
    'SMD':   {'path': './dataset/SMD',   'enc_in': 38, 'anomaly_ratio': 0.5},
    'MSL':   {'path': './dataset/MSL',   'enc_in': 55, 'anomaly_ratio': 10.5},
    'SMAP':  {'path': './dataset/SMAP',  'enc_in': 25, 'anomaly_ratio': 13.1},
}

EMBED_CONFIGS = {
    'timeF':  {'desc': 'TimeFeature (baseline)', 'args': ['--embed', 'timeF']},
    'cftode': {'desc': 'HATE (ours)',            'args': ['--embed', 'cftode']},
}

MODELS = ['Transformer', 'Autoformer', 'FEDformer', 'Nonstationary_Transformer', 'Informer', 'iTransformer']

RESULT_FILES = {
    'classification':    'result_classification.txt',
    'anomaly_detection': 'result_anomaly_detection.txt',
}

# ---------------------------------------------------------------------------
# Dataset availability
# ---------------------------------------------------------------------------
def check_uea_datasets():
    available = []
    for ds in UEA_DATASETS:
        p = Path(f'./dataset/UEA/{ds}')
        if p.exists() and (list(p.glob('*.ts')) or (p / 'TRAIN').exists()):
            available.append(ds)
    return available


def check_anomaly_datasets():
    available = []
    for ds, info in ANOMALY_DATASETS.items():
        p = Path(info['path'])
        if p.exists() and (p / 'train.csv').exists():
            available.append(ds)
    return available


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------
def run_classification(model, dataset, embed_key, extra_args):
    tag = f'cls_{model}_{dataset}_{embed_key}'

    rf = RESULT_FILES['classification']
    if os.path.exists(rf):
        text = Path(rf).read_text()
        if f'UEA_{dataset}_{model}_' in text and f'_eb{embed_key}_' in text:
            return tag, 'SKIP'

    cmd = [
        PYTHON, '-u', 'run.py',
        '--is_training', '1',
        '--task_name', 'classification',
        '--model_id', f'UEA_{dataset}',
        '--model', model,
        '--data', 'UEA',
        '--root_path', f'./dataset/UEA/{dataset}',
        '--e_layers', '2',
        '--d_model', '128',
        '--d_ff', '256',
        '--batch_size', '16',
        '--train_epochs', '30',
        '--patience', '5',
        '--learning_rate', '0.001',
        '--enc_in', '1',
        '--dec_in', '1',
        '--c_out', '1',
        '--itr', '1',
        '--des', f'{embed_key}_cls',
    ] + extra_args

    print(f"[RUN] {tag}", flush=True)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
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


def run_anomaly(model, dataset, embed_key, extra_args):
    info = ANOMALY_DATASETS[dataset]
    enc = info['enc_in']
    ar = info['anomaly_ratio']
    tag = f'ad_{model}_{dataset}_{embed_key}'

    rf = RESULT_FILES['anomaly_detection']
    if os.path.exists(rf):
        text = Path(rf).read_text()
        if f'{dataset}_{model}_' in text and f'_eb{embed_key}_' in text:
            return tag, 'SKIP'

    cmd = [
        PYTHON, '-u', 'run.py',
        '--is_training', '1',
        '--task_name', 'anomaly_detection',
        '--model_id', f'{dataset}_anomaly',
        '--model', model,
        '--data', dataset,
        '--root_path', info['path'],
        '--seq_len', '100',
        '--label_len', '0',
        '--pred_len', '0',
        '--e_layers', '2',
        '--d_model', '128',
        '--d_ff', '128',
        '--batch_size', '128',
        '--train_epochs', '10',
        '--patience', '3',
        '--learning_rate', '0.0001',
        '--enc_in', str(enc),
        '--dec_in', str(enc),
        '--c_out', str(enc),
        '--anomaly_ratio', str(ar),
        '--itr', '1',
        '--des', f'{embed_key}_ad',
    ] + extra_args

    print(f"[RUN] {tag}", flush=True)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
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


# ---------------------------------------------------------------------------
# Result parsing
# ---------------------------------------------------------------------------
def collect_classification_results():
    f = Path(RESULT_FILES['classification'])
    if not f.exists():
        return {}
    results = {}
    lines = f.read_text().splitlines()
    for i, line in enumerate(lines):
        if i + 1 < len(lines):
            m = re.search(r'accuracy:([\d.]+)', lines[i + 1])
            if m:
                results[line.strip()] = {'accuracy': float(m.group(1))}
    return results


def collect_anomaly_results():
    f = Path(RESULT_FILES['anomaly_detection'])
    if not f.exists():
        return {}
    results = {}
    lines = f.read_text().splitlines()
    for i, line in enumerate(lines):
        if i + 1 < len(lines):
            m_acc = re.search(r'Accuracy\s*:\s*([\d.]+)', lines[i + 1])
            m_f1 = re.search(r'F-score\s*:\s*([\d.]+)', lines[i + 1])
            m_prec = re.search(r'Precision\s*:\s*([\d.]+)', lines[i + 1])
            m_rec = re.search(r'Recall\s*:\s*([\d.]+)', lines[i + 1])
            if m_f1:
                results[line.strip()] = {
                    'accuracy': float(m_acc.group(1)) if m_acc else 0,
                    'f1': float(m_f1.group(1)),
                    'precision': float(m_prec.group(1)) if m_prec else 0,
                    'recall': float(m_rec.group(1)) if m_rec else 0,
                }
    return results


def to_int_if_possible(v):
    """Round to int if close to integer; helps with n=3 showing as 3.0"""
    iv = int(round(v, 4) * 10000) / 10000
    return iv


def generate_summary(cls_raw, ad_raw):
    summary = {
        'classification': {},
        'anomaly_detection': {},
        'generated_at': datetime.now().isoformat(),
    }

    for ds in UEA_DATASETS:
        summary['classification'][ds] = {}
        for ek in EMBED_CONFIGS:
            matches = {k: v for k, v in cls_raw.items() if ds in k and ek in k}
            if matches:
                accs = [v['accuracy'] for v in matches.values()]
                summary['classification'][ds][ek] = {
                    'desc': EMBED_CONFIGS[ek]['desc'],
                    'accuracy': round(max(accs), 4),
                }
        if set(EMBED_CONFIGS.keys()).issubset(summary['classification'][ds]):
            tf = summary['classification'][ds]['timeF']['accuracy']
            ht = summary['classification'][ds]['cftode']['accuracy']
            summary['classification'][ds]['delta'] = round(ht - tf, 4)

    for ds in ANOMALY_DATASETS:
        summary['anomaly_detection'][ds] = {}
        for ek in EMBED_CONFIGS:
            matches = {k: v for k, v in ad_raw.items() if ds in k and ek in k}
            if matches:
                f1s = [v['f1'] for v in matches.values()]
                summary['anomaly_detection'][ds][ek] = {
                    'desc': EMBED_CONFIGS[ek]['desc'],
                    'f1': round(max(f1s), 4),
                    'precision': round(max([v['precision'] for v in matches.values()]), 4),
                    'recall': round(max([v['recall'] for v in matches.values()]), 4),
                }
        if set(EMBED_CONFIGS.keys()).issubset(summary['anomaly_detection'][ds]):
            tf = summary['anomaly_detection'][ds]['timeF']['f1']
            ht = summary['anomaly_detection'][ds]['cftode']['f1']
            summary['anomaly_detection'][ds]['delta_f1'] = round(ht - tf, 4)

    # Global averages
    for task, metric in [('classification', 'accuracy'), ('anomaly_detection', 'f1')]:
        for ek in EMBED_CONFIGS:
            vals = []
            for key, ds_data in summary[task].items():
                if not isinstance(ds_data, dict):
                    continue
                if ek in ds_data:
                    vals.append(ds_data[ek][metric])
            if vals:
                summary[task][f'avg_{ek}'] = round(sum(vals) / len(vals), 4)

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    avail_uea = check_uea_datasets()
    missing_uea = [d for d in UEA_DATASETS if d not in avail_uea]
    avail_ad = check_anomaly_datasets()
    missing_ad = [d for d in ANOMALY_DATASETS if d not in avail_ad]

    print("=" * 60)
    print("P0-1: Cross-Task Generalization")
    print(f"  Models: {MODELS}")
    print(f"  Embed: timeF vs cftode (HATE)")
    print("=" * 60)
    print(f"\nClassification (5 UEA): {avail_uea if avail_uea else 'NONE available'}")
    print(f"Anomaly Detection (3):  {avail_ad if avail_ad else 'NONE available'}")

    if missing_uea or missing_ad:
        print("\n*** MISSING DATASETS ***")
        if missing_uea:
            print(f"  UEA: {missing_uea}")
        if missing_ad:
            print(f"  Anomaly: {missing_ad}")
        print()
        print("  === HOW TO DOWNLOAD ===")
        print()
        print("  UEA Classification (5 datasets, ~50MB):")
        print("    wget http://www.timeseriesclassification.com/aeon-toolkit/Archives/Multivariate2018_ts.zip")
        print("    unzip Multivariate2018_ts.zip -d dataset/UEA/")
        print("    # Then keep only the 5 needed folders, delete rest to save space")
        print()
        print("  Anomaly Detection (SMD, MSL, SMAP):")
        print("    # SMD (~200MB)")
        print("    git clone --depth 1 https://github.com/NetManAIOps/OmniAnomaly.git _tmp_omni")
        print("    cp -r _tmp_omni/ServerMachineDataset dataset/SMD")
        print("    rm -rf _tmp_omni")
        print()
        print("    # MSL & SMAP (~50MB)")
        print("    git clone --depth 1 https://github.com/khundman/telemanom.git _tmp_tm")
        print("    cp -r _tmp_tm/data/* dataset/")
        print("    rm -rf _tmp_tm")
        print()
        if not avail_uea and not avail_ad:
            print("  No datasets available. Download them first, then re-run.")
            return

    total = len(MODELS) * len(avail_uea) * 2 + len(MODELS) * len(avail_ad) * 2
    print(f"\nTotal experiments: {total} ({len(MODELS)}×{len(avail_uea)} cls + {len(MODELS)}×{len(avail_ad)} ad) ×2 embed")
    print()

    ok, fail, skip = 0, 0, 0

    for model in MODELS:
        for ds in avail_uea:
            for ek, cfg in EMBED_CONFIGS.items():
                tag, status = run_classification(model, ds, ek, cfg['args'])
                if status == 'OK':   ok += 1
                elif status == 'SKIP': skip += 1
                else: fail += 1

    for model in MODELS:
        for ds in avail_ad:
            for ek, cfg in EMBED_CONFIGS.items():
                tag, status = run_anomaly(model, ds, ek, cfg['args'])
                if status == 'OK':   ok += 1
                elif status == 'SKIP': skip += 1
                else: fail += 1

    print(f"\nDone: {ok} OK, {skip} skipped, {fail} failed / {total}", flush=True)

    cls_raw = collect_classification_results()
    ad_raw = collect_anomaly_results()
    all_raw = {'classification': cls_raw, 'anomaly_detection': ad_raw}
    with open('cross_task_results.json', 'w') as f:
        json.dump(all_raw, f, indent=2)

    summary = generate_summary(cls_raw, ad_raw)
    with open('cross_task_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Paper-ready output
    print("\n" + "=" * 60)
    print("PAPER-READY CROSS-TASK SUMMARY")
    print("=" * 60)

    print("\n--- Classification (Accuracy) ---")
    print(f"{'Dataset':<25} {'timeF':>8} {'cftode':>8} {'Delta':>8}")
    print("-" * 52)
    cls_acc = {'timeF': [], 'cftode': []}
    for ds in UEA_DATASETS:
        d = summary['classification'].get(ds, {})
        if 'timeF' in d and 'cftode' in d:
            tf, ht, delta = d['timeF']['accuracy'], d['cftode']['accuracy'], d['delta']
            cls_acc['timeF'].append(tf); cls_acc['cftode'].append(ht)
            print(f"{ds:<25} {tf:8.4f} {ht:8.4f} {delta:+8.4f}")
    if cls_acc['timeF']:
        tf_m = sum(cls_acc['timeF']) / len(cls_acc['timeF'])
        ht_m = sum(cls_acc['cftode']) / len(cls_acc['cftode'])
        print("-" * 52)
        print(f"{'AVERAGE':<25} {tf_m:8.4f} {ht_m:8.4f} {ht_m-tf_m:+8.4f}")

    print("\n--- Anomaly Detection (F1-score) ---")
    print(f"{'Dataset':<10} {'timeF':>8} {'cftode':>8} {'Delta':>8}")
    print("-" * 38)
    ad_f1 = {'timeF': [], 'cftode': []}
    for ds in ANOMALY_DATASETS:
        d = summary['anomaly_detection'].get(ds, {})
        if 'timeF' in d and 'cftode' in d:
            tf, ht, delta = d['timeF']['f1'], d['cftode']['f1'], d['delta_f1']
            ad_f1['timeF'].append(tf); ad_f1['cftode'].append(ht)
            print(f"{ds:<10} {tf:8.4f} {ht:8.4f} {delta:+8.4f}")
    if ad_f1['timeF']:
        tf_m = sum(ad_f1['timeF']) / len(ad_f1['timeF'])
        ht_m = sum(ad_f1['cftode']) / len(ad_f1['cftode'])
        print("-" * 38)
        print(f"{'AVERAGE':<10} {tf_m:8.4f} {ht_m:8.4f} {ht_m-tf_m:+8.4f}")

    print(f"\nResults saved: cross_task_results.json, cross_task_summary.json")


if __name__ == '__main__':
    main()
