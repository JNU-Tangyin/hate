#!/usr/bin/env python3
import subprocess, json, re, os
from pathlib import Path
from datetime import datetime

PYTHON = "/root/miniconda3/bin/python3"
DATASETS = {
    "ETTh1": {"data": "ETTh1", "root_path": "./dataset/ETT-small", "data_path": "ETTh1.csv"},
    "ETTm2": {"data": "ETTm2", "root_path": "./dataset/ETT-small", "data_path": "ETTm2.csv"},
}
PRED_LENS = [96, 192, 336]
MODELS = ["Autoformer", "FEDformer"]
ALPHA_VALUES = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
RESULTS_FILE = "ablation_alpha_sensitivity_results.json"
LOG_FILE = "ablation_alpha_log.txt"

def load_existing():
    p = Path(RESULTS_FILE)
    if p.exists():
        try:
            return json.loads(p.read_text()).get("results", {})
        except:
            return {}
    return {}

def run_exp(model, ds_key, pl, alpha):
    ds = DATASETS[ds_key]
    tag = f"{model}/{ds_key}/pl{pl}/alpha={alpha}"
    cmd = [PYTHON, "-u", "run.py", "--is_training", "1", "--task_name", "long_term_forecast",
        "--model_id", f"{ds_key}_96_{pl}_alpha_{alpha}", "--model", model,
        "--data", ds["data"], "--root_path", ds["root_path"], "--data_path", ds["data_path"],
        "--features", "S", "--seq_len", "96", "--label_len", "48", "--pred_len", str(pl),
        "--enc_in", "1", "--dec_in", "1", "--c_out", "1",
        "--e_layers", "1", "--d_layers", "1", "--d_model", "512", "--d_ff", "2048",
        "--dropout", "0.1", "--batch_size", "32", "--train_epochs", "10",
        "--patience", "3", "--learning_rate", "0.0001", "--embed", "cftode",
        "--alpha_init", str(alpha), "--itr", "1", "--des", f"alpha_{alpha}"]
    print(f"[RUN] {tag}", flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(f"[RUN] {tag} @ {datetime.now()}\n")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        if r.returncode == 0:
            print("  OK", flush=True)
            with open(LOG_FILE, "a") as f:
                f.write("  OK\n")
            return True
        else:
            e = r.stderr[-300:] if r.stderr else "no stderr"
            print(f"  FAIL: {e[:150]}", flush=True)
            with open(LOG_FILE, "a") as f:
                f.write(f"  FAIL: {e[:150]}\n")
            return False
    except subprocess.TimeoutExpired:
        print("  TIMEOUT (2h)", flush=True)
        with open(LOG_FILE, "a") as f:
            f.write("  TIMEOUT\n")
        return False

def collect_results():
    p = Path("result_long_term_forecast.txt")
    if not p.exists():
        return {}
    results = {}
    lines = p.read_text().splitlines()
    for i, line in enumerate(lines):
        if "alpha_" not in line:
            continue
        if i + 1 < len(lines):
            m_mse = re.search(r"mse:([\d.]+)", lines[i + 1])
            m_mae = re.search(r"mae:([\d.]+)", lines[i + 1])
            if m_mse and m_mae:
                results[line.strip()] = {"mse": float(m_mse.group(1)), "mae": float(m_mae.group(1))}
    return results

def main():
    existing = load_existing()
    total = len(MODELS) * len(DATASETS) * len(PRED_LENS) * len(ALPHA_VALUES)
    print(f"Alpha Sensitivity v2 -- {total} experiments, existing: {len(existing)}", flush=True)
    ok, fail, skip_count = 0, 0, 0
    for model in MODELS:
        for ds in DATASETS:
            for pl in PRED_LENS:
                for alpha in ALPHA_VALUES:
                    tag = f"{model}/{ds}/pl{pl}/alpha={alpha}"
                    if tag in existing:
                        print(f"[SKIP] {tag}")
                        skip_count += 1
                        continue
                    if run_exp(model, ds, pl, alpha):
                        ok += 1
                    else:
                        fail += 1
                    results = collect_results()
                    with open(RESULTS_FILE, "w") as f:
                        json.dump({
                            "alpha_values": ALPHA_VALUES, "results": results,
                            "completed": ok + skip_count, "failed": fail
                        }, f, indent=2)
    print(f"\nDone: {ok} OK, {skip_count} skipped, {fail} failed", flush=True)
    results = collect_results()
    print("\nSummary:", flush=True)
    for alpha in ALPHA_VALUES:
        ar = {k: v for k, v in results.items() if f"alpha_{alpha}" in k and isinstance(v, dict) and "mse" in v}
        if ar:
            am = sum(r["mse"] for r in ar.values()) / len(ar)
            aa = sum(r["mae"] for r in ar.values()) / len(ar)
            print(f"  beta={alpha:.2f}: MSE={am:.4f} MAE={aa:.4f} ({len(ar)} runs)", flush=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump({
            "alpha_values": ALPHA_VALUES, "results": results,
            "completed": ok + skip_count, "failed": fail
        }, f, indent=2)
    print(f"\nSaved to {RESULTS_FILE}", flush=True)

if __name__ == "__main__":
    main()
