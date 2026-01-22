"""
Evaluation metrics and evaluation script for ECG signal reconstruction.
"""

import numpy as np
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class ECGMetrics:
    """
    Collection of metrics for evaluating ECG signal reconstruction.
    """
    
    @staticmethod
    def rmse(predicted: np.ndarray, target: np.ndarray) -> float:
        """
        Root Mean Square Error.
        
        Args:
            predicted: Predicted signal
            target: Ground truth signal
            
        Returns:
            RMSE value
        """
        return np.sqrt(np.mean((predicted - target) ** 2))
    
    @staticmethod
    def mae(predicted: np.ndarray, target: np.ndarray) -> float:
        """Mean Absolute Error"""
        return np.mean(np.abs(predicted - target))
    
    @staticmethod
    def mape(predicted: np.ndarray, target: np.ndarray) -> float:
        """Mean Absolute Percentage Error"""
        mask = np.abs(target) > 1e-6
        if np.sum(mask) == 0:
            return 0.0
        return 100.0 * np.mean(np.abs((predicted[mask] - target[mask]) / target[mask]))
    
    @staticmethod
    def pearson_correlation(predicted: np.ndarray, target: np.ndarray) -> float:
        """
        Pearson correlation coefficient.
        Measures shape similarity.
        """
        if len(predicted) < 2 or len(target) < 2:
            return 0.0
        
        pred_centered = predicted - np.mean(predicted)
        targ_centered = target - np.mean(target)
        
        numerator = np.sum(pred_centered * targ_centered)
        denominator = np.sqrt(np.sum(pred_centered ** 2) * np.sum(targ_centered ** 2))
        
        if denominator < 1e-10:
            return 0.0
        
        return numerator / denominator
    
    @staticmethod
    def dtw_distance(predicted: np.ndarray, target: np.ndarray) -> float:
        """
        Dynamic Time Warping distance.
        Measures similarity allowing temporal distortions.
        """
        n, m = len(predicted), len(target)
        
        # Create cost matrix
        dtw_matrix = np.full((n + 1, m + 1), np.inf)
        dtw_matrix[0, 0] = 0
        
        # Fill matrix
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = np.abs(predicted[i - 1] - target[j - 1])
                dtw_matrix[i, j] = cost + min(
                    dtw_matrix[i - 1, j],
                    dtw_matrix[i, j - 1],
                    dtw_matrix[i - 1, j - 1]
                )
        
        return dtw_matrix[n, m]
    
    @staticmethod
    def normalized_dtw(predicted: np.ndarray, target: np.ndarray) -> float:
        """Normalized DTW (0-1 scale)"""
        dtw = ECGMetrics.dtw_distance(predicted, target)
        max_val = max(np.abs(predicted).max(), np.abs(target).max())
        if max_val < 1e-10:
            return 0.0
        return dtw / (max_val * (len(predicted) + len(target)))
    
    @staticmethod
    def signal_to_noise_ratio(predicted: np.ndarray, target: np.ndarray) -> float:
        """
        SNR: Power of signal / Power of noise.
        Higher is better.
        """
        error = predicted - target
        signal_power = np.mean(target ** 2)
        noise_power = np.mean(error ** 2)
        
        if noise_power < 1e-10:
            return 100.0
        
        snr_db = 10 * np.log10(signal_power / noise_power)
        return snr_db
    
    @staticmethod
    def psnr(predicted: np.ndarray, target: np.ndarray, max_val: float = 10.0) -> float:
        """
        Peak Signal-to-Noise Ratio.
        
        Args:
            max_val: Expected maximum value (e.g., 10 for ±10 mV)
        """
        mse = np.mean((predicted - target) ** 2)
        if mse < 1e-10:
            return 100.0
        return 20 * np.log10(max_val / np.sqrt(mse))
    
    @staticmethod
    def frequency_correlation(predicted: np.ndarray, target: np.ndarray) -> float:
        """
        Correlation in frequency domain.
        Measures waveform shape similarity.
        """
        # FFT
        pred_fft = np.fft.rfft(predicted)
        targ_fft = np.fft.rfft(target)
        
        # Magnitude correlation
        pred_mag = np.abs(pred_fft)
        targ_mag = np.abs(targ_fft)
        
        # Normalize
        pred_mag = pred_mag / (np.linalg.norm(pred_mag) + 1e-10)
        targ_mag = targ_mag / (np.linalg.norm(targ_mag) + 1e-10)
        
        # Align lengths
        min_len = min(len(pred_mag), len(targ_mag))
        
        return np.dot(pred_mag[:min_len], targ_mag[:min_len])
    
    @staticmethod
    def waveform_consistency(predicted: np.ndarray, target: np.ndarray, window_size: int = 100) -> float:
        """
        Consistency of waveform features.
        Compares local peaks and troughs.
        """
        from scipy.signal import find_peaks
        
        # Find peaks
        pred_peaks, _ = find_peaks(predicted, distance=window_size // 2)
        targ_peaks, _ = find_peaks(target, distance=window_size // 2)
        
        # Ensure at least one peak
        if len(pred_peaks) == 0 or len(targ_peaks) == 0:
            return 0.5
        
        # Count peak consistency
        consistent_peaks = 0
        for pp in pred_peaks:
            # Find nearest target peak
            distances = np.abs(targ_peaks - pp)
            if np.min(distances) < window_size:
                consistent_peaks += 1
        
        return consistent_peaks / max(len(pred_peaks), len(targ_peaks))


class Evaluator:
    """
    Full evaluation pipeline for ECG reconstruction models.
    """
    
    def __init__(self):
        self.metrics = ECGMetrics()
    
    def evaluate_signal(
        self,
        predicted: np.ndarray,
        target: np.ndarray,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate a single predicted signal.
        
        Args:
            predicted: Predicted ECG signal
            target: Ground truth ECG signal
            verbose: Print results
            
        Returns:
            Dict of metric values
        """
        results = {
            'rmse': self.metrics.rmse(predicted, target),
            'mae': self.metrics.mae(predicted, target),
            'mape': self.metrics.mape(predicted, target),
            'pearson_corr': self.metrics.pearson_correlation(predicted, target),
            'dtw_distance': self.metrics.dtw_distance(predicted, target),
            'normalized_dtw': self.metrics.normalized_dtw(predicted, target),
            'snr_db': self.metrics.signal_to_noise_ratio(predicted, target),
            'psnr': self.metrics.psnr(predicted, target),
            'freq_corr': self.metrics.frequency_correlation(predicted, target),
            'waveform_consistency': self.metrics.waveform_consistency(predicted, target)
        }
        
        if verbose:
            self._print_results(results)
        
        return results
    
    def evaluate_batch(
        self,
        predicted_batch: np.ndarray,
        target_batch: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Evaluate batch of signals.
        
        Args:
            predicted_batch: (B, signal_length)
            target_batch: (B, signal_length)
            
        Returns:
            Dict of metric arrays
        """
        num_samples = len(predicted_batch)
        
        results = {
            'rmse': [],
            'mae': [],
            'mape': [],
            'pearson_corr': [],
            'dtw_distance': [],
            'snr_db': [],
        }
        
        for i in range(num_samples):
            pred = predicted_batch[i]
            targ = target_batch[i]
            
            results['rmse'].append(self.metrics.rmse(pred, targ))
            results['mae'].append(self.metrics.mae(pred, targ))
            results['mape'].append(self.metrics.mape(pred, targ))
            results['pearson_corr'].append(self.metrics.pearson_correlation(pred, targ))
            results['dtw_distance'].append(self.metrics.dtw_distance(pred, targ))
            results['snr_db'].append(self.metrics.signal_to_noise_ratio(pred, targ))
        
        # Convert to arrays and compute statistics
        stats = {}
        for key, values in results.items():
            values = np.array(values)
            stats[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
        
        return stats
    
    def _print_results(self, results: Dict[str, float]):
        """Pretty print results"""
        print("\n" + "="*50)
        print("ECG Reconstruction Evaluation Results")
        print("="*50)
        for metric, value in results.items():
            print(f"{metric:.<30} {value:>10.6f}")
        print("="*50 + "\n")


# Example usage
if __name__ == '__main__':
    # Simulate signals for testing
    np.random.seed(42)
    target = np.sin(np.linspace(0, 4*np.pi, 1000)) + 0.1*np.random.randn(1000)
    predicted = target + 0.2*np.random.randn(1000)
    
    evaluator = Evaluator()
    results = evaluator.evaluate_signal(predicted, target)
