#!/usr/bin/env python3
"""
Deep analysis of Traffic dataset characteristics
Compare with ETT datasets to understand why HATE struggles
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller
from scipy.fft import fft
import json

def load_dataset(name, path):
    """Load dataset and return numpy array"""
    df = pd.read_csv(path)
    # Use first numeric column (excluding date)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        data = df[numeric_cols[0]].values
    else:
        data = df.iloc[:, 1].values  # Skip date column
    return data

def compute_snr(data, trend_window=24):
    """Compute signal-to-noise ratio using trend-seasonal decomposition"""
    # Simple moving average trend
    trend = pd.Series(data).rolling(window=trend_window, center=True).mean().values
    trend = np.nan_to_num(trend)
    # Detrended signal
    residual = data - trend
    # Compute SNR
    signal_power = np.var(trend)
    noise_power = np.var(residual)
    if noise_power > 0:
        snr = 10 * np.log10(signal_power / noise_power)
    else:
        snr = np.inf
    return snr, signal_power, noise_power

def adf_test(data):
    """Augmented Dickey-Fuller test for stationarity"""
    # Remove NaN
    data_clean = data[~np.isnan(data)]
    if len(data_clean) < 100:
        return None, None, None
    result = adfuller(data_clean[:10000])  # Limit to first 10k points
    return result[0], result[1], result[4]['5%']  # stat, p-value, critical value

def compute_frequency_characteristics(data, fs=1.0):
    """Analyze frequency characteristics"""
    # FFT
    fft_vals = fft(data)
    power = np.abs(fft_vals)**2
    freqs = np.fft.fftfreq(len(data), 1/fs)

    # Keep positive frequencies
    pos_mask = freqs > 0
    pos_power = power[pos_mask]
    pos_freqs = freqs[pos_mask]

    # Find dominant frequency
    if len(pos_power) > 0:
        dominant_idx = np.argmax(pos_power)
        dominant_freq = pos_freqs[dominant_idx]
        dominant_power = pos_power[dominant_idx]

        # Compute spectral entropy (measure of frequency distribution uniformity)
        power_norm = pos_power / np.sum(pos_power)
        spectral_entropy = -np.sum(power_norm * np.log(power_norm + 1e-10))
    else:
        dominant_freq = 0
        dominant_power = 0
        spectral_entropy = 0

    # Compute high-frequency ratio
    high_freq_mask = pos_freqs > np.median(pos_freqs)
    if np.sum(pos_power) > 0:
        high_freq_ratio = np.sum(pos_power[high_freq_mask]) / np.sum(pos_power)
    else:
        high_freq_ratio = 0

    return {
        'dominant_freq': float(dominant_freq),
        'dominant_power': float(dominant_power),
        'spectral_entropy': float(spectral_entropy),
        'high_freq_ratio': float(high_freq_ratio)
    }

def compute_volatility(data, window=100):
    """Compute volatility metrics"""
    returns = np.diff(data) / (data[:-1] + 1e-10)
    volatility = np.std(returns)

    # Rolling volatility
    rolling_vol = pd.Series(returns).rolling(window=window).std().values
    rolling_vol = rolling_vol[~np.isnan(rolling_vol)]

    # Volatility of volatility
    if len(rolling_vol) > 1:
        vol_of_vol = np.std(rolling_vol)
    else:
        vol_of_vol = 0

    return {
        'volatility': float(volatility),
        'vol_of_vol': float(vol_of_vol),
        'max_drawdown': float(np.min(returns)) if len(returns) > 0 else 0
    }

def analyze_dataset(name, path):
    """Complete analysis of a dataset"""
    print(f"\n{'='*60}")
    print(f"Analyzing {name}")
    print(f"{'='*60}")

    # Load data
    data = load_dataset(name, path)
    print(f"Data length: {len(data)}")
    print(f"Data range: [{np.min(data):.4f}, {np.max(data):.4f}]")

    # Basic statistics
    stats_result = {
        'name': name,
        'length': int(len(data)),
        'mean': float(np.mean(data)),
        'std': float(np.std(data)),
        'skewness': float(stats.skew(data)),
        'kurtosis': float(stats.kurtosis(data))
    }

    # SNR analysis
    snr, signal_power, noise_power = compute_snr(data)
    stats_result['snr_db'] = float(snr)
    stats_result['signal_power'] = float(signal_power)
    stats_result['noise_power'] = float(noise_power)
    print(f"SNR: {snr:.2f} dB")
    print(f"Signal power: {signal_power:.4f}, Noise power: {noise_power:.4f}")

    # Stationarity test
    adf_stat, adf_pvalue, adf_crit = adf_test(data)
    if adf_stat is not None:
        stats_result['adf_statistic'] = float(adf_stat)
        stats_result['adf_pvalue'] = float(adf_pvalue)
        stats_result['is_stationary'] = bool(adf_pvalue < 0.05)
        print(f"ADF test: stat={adf_stat:.4f}, p-value={adf_pvalue:.4f}")
        print(f"Stationary: {adf_pvalue < 0.05}")
    else:
        stats_result['adf_statistic'] = None
        stats_result['adf_pvalue'] = None
        stats_result['is_stationary'] = None
        print("ADF test: Failed (insufficient data)")

    # Frequency characteristics
    freq_chars = compute_frequency_characteristics(data)
    stats_result.update(freq_chars)
    print(f"Dominant frequency: {freq_chars['dominant_freq']:.6f}")
    print(f"Spectral entropy: {freq_chars['spectral_entropy']:.4f}")
    print(f"High-frequency ratio: {freq_chars['high_freq_ratio']:.4f}")

    # Volatility
    vol_chars = compute_volatility(data)
    stats_result.update(vol_chars)
    print(f"Volatility: {vol_chars['volatility']:.4f}")
    print(f"Vol of vol: {vol_chars['vol_of_vol']:.4f}")

    return stats_result

def main():
    # Datasets to analyze
    datasets = {
        'ETTh1': './dataset/ETT-small/ETTh1.csv',
        'ETTh2': './dataset/ETT-small/ETTh2.csv',
        'ETTm1': './dataset/ETT-small/ETTm1.csv',
        'ETTm2': './dataset/ETT-small/ETTm2.csv',
        'Traffic': './dataset/traffic.csv',
        'Weather': './dataset/weather.csv',
        'Exchange': './dataset/exchange.csv'
    }

    results = {}
    for name, path in datasets.items():
        try:
            results[name] = analyze_dataset(name, path)
        except Exception as e:
            print(f"Error analyzing {name}: {e}")
            results[name] = {'error': str(e)}

    # Comparative analysis
    print(f"\n{'='*60}")
    print("COMPARATIVE ANALYSIS")
    print(f"{'='*60}")

    # Compare Traffic with ETT datasets
    if 'Traffic' in results and 'ETTm2' in results:
        traffic = results['Traffic']
        ettm2 = results['ETTm2']

        print("\nTraffic vs ETTm2:")
        print(f"  SNR: Traffic={traffic.get('snr_db', 0):.2f} dB, ETTm2={ettm2.get('snr_db', 0):.2f} dB")
        print(f"  Spectral Entropy: Traffic={traffic.get('spectral_entropy', 0):.4f}, ETTm2={ettm2.get('spectral_entropy', 0):.4f}")
        print(f"  High-freq ratio: Traffic={traffic.get('high_freq_ratio', 0):.4f}, ETTm2={ettm2.get('high_freq_ratio', 0):.4f}")
        print(f"  Volatility: Traffic={traffic.get('volatility', 0):.4f}, ETTm2={ettm2.get('volatility', 0):.4f}")

        # Key insights
        print("\nKey insights:")
        if traffic.get('snr_db', 0) < ettm2.get('snr_db', 0):
            print(f"  • Traffic has lower SNR ({traffic.get('snr_db', 0):.2f} vs {ettm2.get('snr_db', 0):.2f} dB)")
            print(f"    → Frequency detection more challenging due to noise")

        if traffic.get('spectral_entropy', 0) > ettm2.get('spectral_entropy', 0):
            print(f"  • Traffic has higher spectral entropy ({traffic.get('spectral_entropy', 0):.4f} vs {ettm2.get('spectral_entropy', 0):.4f})")
            print(f"    → Frequency components more uniformly distributed, no clear dominant periods")

        if traffic.get('high_freq_ratio', 0) > ettm2.get('high_freq_ratio', 0):
            print(f"  • Traffic has higher high-frequency ratio ({traffic.get('high_freq_ratio', 0):.4f} vs {ettm2.get('high_freq_ratio', 0):.4f})")
            print(f"    → More energy in high frequencies, trend components weaker")

    # Save results
    with open('dataset_characteristics_analysis.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to dataset_characteristics_analysis.json")

if __name__ == '__main__':
    main()
