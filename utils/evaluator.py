import os
import glob
import numpy as np
import pandas as pd
from scipy.fft import fft, ifft
from utils.metrics import MSE, MAE


class ForecastEvaluator:
    def __init__(self, result_dir, seq_len=96, top_k_freq=5, trend_window=25):
        self.result_dir = result_dir
        self.seq_len = seq_len
        self.top_k_freq = top_k_freq
        self.trend_window = trend_window

    def extract_seasonality(self, signal):
        fft_coeffs = fft(signal)
        fft_copy = np.copy(fft_coeffs)
        indices = np.argsort(np.abs(fft_copy))[:-self.top_k_freq]
        fft_copy[indices] = 0
        seasonality = np.real(ifft(fft_copy))
        return seasonality

    def extract_trend(self, signal):
        return pd.Series(signal).rolling(self.trend_window, center=True, min_periods=1).mean().values

    def trend_capture_rate(self, y_true, y_pred):
        trend_true = self.extract_trend(y_true)
        trend_pred = self.extract_trend(y_pred)
        return np.var(trend_pred) / (np.var(trend_true) + 1e-8)

    def frequency_fidelity(self, y_true, y_pred):
        fft_true = np.fft.fft(y_true)
        fft_pred = np.fft.fft(y_pred)
        psd_true = np.abs(fft_true) ** 2
        psd_pred = np.abs(fft_pred) ** 2
        return np.dot(psd_true, psd_pred) / (np.linalg.norm(psd_true) * np.linalg.norm(psd_pred) + 1e-8)

    def evaluate(self, y_true, y_pred):
        true_season = self.extract_seasonality(y_true)
        pred_season = self.extract_seasonality(y_pred)
        true_trend = self.extract_trend(y_true)
        pred_trend = self.extract_trend(y_pred)

        return {
            "Seasonality_MSE": MSE(true_season, pred_season),
            "Seasonality_MAE": MAE(true_season, pred_season),
            "Trend_MSE": MSE(true_trend, pred_trend),
            "Trend_MAE": MAE(true_trend, pred_trend),
            "Trend_Capture_Rate": self.trend_capture_rate(y_true, y_pred),
            "Frequency_Fidelity": self.frequency_fidelity(y_true, y_pred)
        }

    def find_result_files(self, model_name, dataset_name, pred_len):
        pattern = os.path.join(
            self.result_dir,
            f"long_term_forecast_{dataset_name}_{self.seq_len}_{pred_len}_{model_name}_*ebcftode*"
        )
        matched_dirs = glob.glob(pattern)
        if not matched_dirs:
            return None, None
        dir_path = matched_dirs[0]
        true_path = os.path.join(dir_path, "true.npy")
        pred_path = os.path.join(dir_path, "pred.npy")
        if not (os.path.exists(true_path) and os.path.exists(pred_path)):
            return None, None
        return true_path, pred_path

    def batch_evaluate(self, model_list, data_list, pred_len_list, output_file="component_decomposition_metrics.xlsx"):
        all_results = []
        for dataset in data_list:
            for pred_len in pred_len_list:
                for model in model_list:
                    true_path, pred_path = self.find_result_files(model, dataset, pred_len)
                    if true_path is None or pred_path is None:
                        print(f"[跳过] 找不到路径: {dataset}-{model}-{pred_len}")
                        continue

                    y_true = np.load(true_path).reshape(-1)
                    y_pred = np.load(pred_path).reshape(-1)
                    if y_true.shape != y_pred.shape:
                        print(f"[跳过] 形状不匹配: {dataset}-{model}-{pred_len}")
                        continue

                    result = self.evaluate(y_true, y_pred)
                    result.update({
                        "Dataset": dataset,
                        "Model": model,
                        "Pred_Len": pred_len
                    })
                    all_results.append(result)

        df = pd.DataFrame(all_results)
        df.to_excel(output_file, index=False)
        print(f"✅ 指标已保存至 {output_file}")
