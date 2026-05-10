#!/usr/bin/env python3
"""Run remaining FEDformer ETTm2 alpha ablation experiments in parallel."""
import subprocess
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

PYTHON = "/root/miniconda3/bin/python3"
MAX_PARALLEL = 4  # 4 parallel jobs, each ~2GB VRAM, total ~8GB / 24GB

# All remaining experiments: FEDformer ETTm2
EXPERIMENTS = []
for pl in [192, 336]:
    for alpha in [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
        EXPERIMENTS.append((pl, alpha))

def check_done(pl, alpha):
    """Check if experiment already has results."""
    result_file = "result_long_term_forecast.txt"
    if not os.path.exists(result_file):
        return False
    with open(result_file) as f:
        content = f.read()
    pattern = f"ETTm2_96_{pl}_alpha_{alpha}_FEDformer"
    return pattern in content

def run_one(pl, alpha):
    tag = f"FEDformer/ETTm2/pl{pl}/alpha={alpha}"
    if check_done(pl, alpha):
        return tag, "SKIP"

    cmd = [
        PYTHON, "-u", "run.py",
        "--is_training", "1",
        "--task_name", "long_term_forecast",
        "--model_id", f"ETTm2_96_{pl}_alpha_{alpha}",
        "--model", "FEDformer",
        "--data", "ETTm2",
        "--root_path", "./dataset/ETT-small",
        "--data_path", "ETTm2.csv",
        "--features", "S",
        "--seq_len", "96",
        "--label_len", "48",
        "--pred_len", str(pl),
        "--enc_in", "1", "--dec_in", "1", "--c_out", "1",
        "--e_layers", "1", "--d_layers", "1",
        "--d_model", "512", "--d_ff", "2048",
        "--dropout", "0.1",
        "--batch_size", "32",
        "--train_epochs", "10",
        "--patience", "3",
        "--learning_rate", "0.0001",
        "--embed", "cftode",
        "--alpha_init", str(alpha),
        "--itr", "1",
        "--des", f"alpha_{alpha}",
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        if result.returncode == 0:
            return tag, "OK"
        else:
            return tag, f"FAIL(rc={result.returncode})"
    except subprocess.TimeoutExpired:
        return tag, "TIMEOUT"
    except Exception as e:
        return tag, f"ERROR({e})"

def main():
    os.chdir("/root/TimeEmbedding")

    # Filter out already-done experiments
    todo = [(pl, alpha) for pl, alpha in EXPERIMENTS if not check_done(pl, alpha)]
    print(f"Total remaining: {len(todo)} experiments")
    print(f"Parallelism: {MAX_PARALLEL}")
    for pl, alpha in todo:
        print(f"  - FEDformer/ETTm2/pl{pl}/alpha={alpha}")
    print()

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=MAX_PARALLEL) as executor:
        futures = {executor.submit(run_one, pl, alpha): (pl, alpha) for pl, alpha in todo}
        done_count = 0
        for future in as_completed(futures):
            pl, alpha = futures[future]
            tag, status = future.result()
            done_count += 1
            elapsed = time.time() - t0
            print(f"[{done_count}/{len(todo)}] {tag}: {status}  (elapsed {elapsed/60:.1f}min)")

    total = time.time() - t0
    print(f"\nAll done in {total/60:.1f} minutes")

if __name__ == "__main__":
    main()
