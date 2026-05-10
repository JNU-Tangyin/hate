import os
import glob
import numpy as np
import pandas as pd
from utils.metrics import MSE, MAE
from scipy.fft import fft, ifft
import matplotlib.pyplot as plt

def extract_seasonality(signal, top_k=5):
    fft_coeffs = fft(signal)
    fft_copy = np.copy(fft_coeffs)
    indices = np.argsort(np.abs(fft_copy))[:-top_k]
    fft_copy[indices] = 0
    seasonality = np.real(ifft(fft_copy))
    return seasonality

def extract_trend(signal, window=25):
    return pd.Series(signal).rolling(window, center=True, min_periods=1).mean().values

def evaluate_component(true, pred):
    return MSE(true, pred), MAE(true, pred)

def trend_capture_rate(true_series, pred_series, window=25):
    """
    趋势捕获率：预测趋势方差 / 真实趋势方差
    越接近 1 越好
    """
    true_trend = pd.Series(true_series).rolling(window=window, center=True, min_periods=1).mean().values
    pred_trend = pd.Series(pred_series).rolling(window=window, center=True, min_periods=1).mean().values

    var_true = np.var(true_trend)
    var_pred = np.var(pred_trend)

    return var_pred / var_true

def frequency_fidelity(y_true, y_pred):
    """
    频率保真度：频域相似性（越接近 1 越好）
    """
    fft_true = np.fft.fft(y_true)
    fft_pred = np.fft.fft(y_pred)

    psd_true = np.abs(fft_true) ** 2
    psd_pred = np.abs(fft_pred) ** 2

    similarity = np.dot(psd_true, psd_pred) / (np.linalg.norm(psd_true) * np.linalg.norm(psd_pred))
    return similarity


def find_result_files(results_dir, model_name, dataset_name, seq_len, pred_len):
    # 模糊匹配路径前缀，匹配类似 long_term_forecast_ETTh1_96_192_TimesNet_...
    pattern = os.path.join(
        results_dir,
        f"long_term_forecast_{dataset_name}_{seq_len}_{pred_len}_{model_name}_*ebcftode*"
    )
    matched_dirs = glob.glob(pattern)
    if not matched_dirs:
        print(f"[未找到] {pattern}")
        return None, None

    matched_dir = matched_dirs[0]
    true_path = os.path.join(matched_dir, "true.npy")
    pred_path = os.path.join(matched_dir, "pred.npy")

    if not os.path.exists(true_path) or not os.path.exists(pred_path):
        print(f"[缺文件] {true_path} 或 {pred_path} 不存在")
        return None, None
    return true_path, pred_path

if __name__ == "__main__":
    model_list = [
        'Autoformer','Transformer','TimesNet','FEDformer'
    ]
    data_list = ["ETTm2"]
    pred_len_list = [192]
    seq_len = 96
    result_dir = "./results"

    all_results = []

    for dataset in data_list:
        for pred_len in pred_len_list:
            for model in model_list:
                true_path, pred_path = find_result_files(result_dir, model, dataset, seq_len, pred_len)
                if true_path is None or pred_path is None:
                    continue

                true_series = np.load(true_path).reshape(-1)
                pred_series = np.load(pred_path).reshape(-1)

                if true_series.shape != pred_series.shape:
                    print(f"[跳过] 形状不匹配: {model}_{dataset}_{pred_len}")
                    continue

                true_season = extract_seasonality(true_series, top_k=5)
                true_trend = extract_trend(true_series, window=25)

                pred_season = extract_seasonality(pred_series, top_k=5)
                pred_trend = extract_trend(pred_series, window=25)

                season_mse, season_mae = evaluate_component(true_season, pred_season)
                trend_mse, trend_mae = evaluate_component(true_trend, pred_trend)

                trend_cr = trend_capture_rate(true_series, pred_series, window=25)

                freq_fid = frequency_fidelity(true_series, pred_series)

                all_results.append({
                    "Dataset": dataset,
                    "Model": model,
                    "Pred_Len": pred_len,
                    "Seasonality_MSE": season_mse,
                    "Seasonality_MAE": season_mae,
                    "Trend_MSE": trend_mse,
                    "Trend_MAE": trend_mae,
                    "Trend_Capture_Rate": trend_cr,
                    "Frequency_Fidelity": freq_fid
                })

    df = pd.DataFrame(all_results)
    df.to_excel("component_decomposition_metrics.xlsx", index=False)
    print("✅ 已保存 component_decomposition_metrics.xlsx")
