"""
Time-Series Reconstruction Module
Converts pixel coordinates to mV and time-aligned ECG signals.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from scipy.interpolate import interp1d


class CalibrationExtractor:
    """
    Detects and extracts calibration information from ECG image.
    Uses grid lines to determine mV/pixel and time/pixel ratios.
    """
    
    def __init__(self):
        """Standard ECG grid calibration (typical values)"""
        # Standard ECG paper
        self.small_square_mV = 0.1  # Small square = 0.1 mV
        self.large_square_mV = 0.5  # Large square = 0.5 mV
        self.large_square_mm = 5.0  # Large square = 5 mm
        self.paper_speed = 25  # mm/sec (standard)
        self.sampling_rate = 500  # Hz (typical)
    
    def extract_from_grid(self, grid_info: Dict) -> Dict:
        """
        Extract calibration from detected grid.
        
        Args:
            grid_info: Dict with 'horizontal_spacing_px', 'vertical_spacing_px'
            
        Returns:
            Dict with mV_per_pixel, time_per_pixel, etc.
        """
        if grid_info is None or not grid_info.get('grid_detected'):
            return self._default_calibration()
        
        h_spacing = grid_info.get('horizontal_spacing_px', 50)
        v_spacing = grid_info.get('vertical_spacing_px', 50)
        
        # Assume horizontal spacing corresponds to large squares (0.2 sec at 25 mm/sec)
        # 5 mm (large square) / 25 mm/sec = 0.2 sec
        # At 500 Hz, that's 100 samples
        
        # Assume vertical spacing corresponds to large squares (2.5 mV, 5 small squares)
        
        return {
            'mV_per_pixel': self.small_square_mV / (v_spacing / 5.0),
            'time_per_pixel': 0.2 / h_spacing,  # 0.2 sec per large square
            'sampling_rate': self.sampling_rate,
            'grid_detected': True
        }
    
    def _default_calibration(self) -> Dict:
        """Return default calibration if grid not detected"""
        return {
            'mV_per_pixel': 0.01,  # Typical: ~0.01 mV per pixel
            'time_per_pixel': 0.001,  # Typical: ~1 ms per pixel
            'sampling_rate': self.sampling_rate,
            'grid_detected': False
        }


class PixelToVoltageMapper:
    """
    Maps pixel coordinates to voltage values.
    """
    
    def __init__(self, mV_range: float = 10.0):
        """
        Args:
            mV_range: Typical voltage range displayed (mV)
        """
        self.mV_range = mV_range
    
    def pixel_to_voltage(
        self,
        y_pixel: np.ndarray,
        image_height: int,
        mV_per_pixel: float = 0.01,
        reference_y: Optional[int] = None
    ) -> np.ndarray:
        """
        Convert pixel y-coordinate to voltage.
        
        Args:
            y_pixel: Array of y-pixel coordinates
            image_height: Height of image (pixels)
            mV_per_pixel: Calibration factor
            reference_y: Reference y pixel (center line, typically image_height/2)
            
        Returns:
            Voltage values in mV
        """
        if reference_y is None:
            reference_y = image_height / 2.0
        
        # Distance from reference (positive = down = negative voltage)
        y_distance = reference_y - y_pixel
        
        # Convert to voltage
        voltage = y_distance * mV_per_pixel
        
        return voltage
    
    def normalize_voltage(self, voltage: np.ndarray, target_range: float = 10.0) -> np.ndarray:
        """
        Normalize voltage to expected range.
        
        Args:
            voltage: Raw voltage array
            target_range: Expected range (mV)
            
        Returns:
            Normalized voltage
        """
        current_range = np.max(voltage) - np.min(voltage)
        
        if current_range < 1e-6:
            return voltage
        
        scale = target_range / current_range
        
        # Center and scale
        centered = voltage - np.mean(voltage)
        normalized = centered * scale
        
        return normalized


class PixelToTimeMapper:
    """
    Maps pixel coordinates to time values.
    """
    
    def __init__(self, sampling_rate: float = 500.0):
        """
        Args:
            sampling_rate: Sampling frequency in Hz
        """
        self.sampling_rate = sampling_rate
        self.time_per_sample = 1.0 / sampling_rate
    
    def pixel_to_time(
        self,
        x_pixel: np.ndarray,
        time_per_pixel: float = 0.001,
        reference_x: float = 0.0
    ) -> np.ndarray:
        """
        Convert pixel x-coordinate to time.
        
        Args:
            x_pixel: Array of x-pixel coordinates
            time_per_pixel: Calibration factor (seconds per pixel)
            reference_x: Reference x position (typically 0)
            
        Returns:
            Time values in seconds
        """
        x_distance = x_pixel - reference_x
        time = x_distance * time_per_pixel
        
        return time
    
    def map_to_samples(self, time: np.ndarray) -> np.ndarray:
        """
        Convert time to sample indices.
        
        Args:
            time: Time values in seconds
            
        Returns:
            Sample indices
        """
        sample_idx = np.round(time * self.sampling_rate).astype(np.int32)
        return sample_idx


class SignalReconstructor:
    """
    Main class for reconstructing ECG signals from coordinates.
    """
    
    def __init__(self, sampling_rate: float = 500.0, mV_range: float = 10.0):
        """
        Args:
            sampling_rate: Target sampling frequency (Hz)
            mV_range: Voltage range (mV)
        """
        self.sampling_rate = sampling_rate
        self.mV_range = mV_range
        
        self.voltage_mapper = PixelToVoltageMapper(mV_range)
        self.time_mapper = PixelToTimeMapper(sampling_rate)
    
    def reconstruct_signal(
        self,
        coordinates: np.ndarray,
        image_height: int,
        image_width: int,
        calibration: Dict,
        duration: Optional[float] = None,
        interpolation: str = 'cubic'
    ) -> np.ndarray:
        """
        Reconstruct ECG signal from pixel coordinates.
        
        Args:
            coordinates: (N, 2) array of (x, y) pixel coordinates
            image_height: Image height in pixels
            image_width: Image width in pixels
            calibration: Dict with mV_per_pixel, time_per_pixel, etc.
            duration: Duration in seconds (if None, inferred from x range)
            interpolation: 'linear', 'cubic', 'quadratic'
            
        Returns:
            1D array of signal values in mV
        """
        if len(coordinates) < 2:
            return np.array([])
        
        x_px = coordinates[:, 0]
        y_px = coordinates[:, 1]
        
        mV_per_pixel = calibration.get('mV_per_pixel', 0.01)
        time_per_pixel = calibration.get('time_per_pixel', 0.001)
        
        # Convert to voltage
        voltage = self.voltage_mapper.pixel_to_voltage(y_px, image_height, mV_per_pixel)
        
        # Convert to time
        time = self.time_mapper.pixel_to_time(x_px, time_per_pixel)
        
        # Normalize voltage
        voltage = self.voltage_mapper.normalize_voltage(voltage, self.mV_range)
        
        # Determine signal duration
        if duration is None:
            duration = (np.max(time) - np.min(time)) * 1.1  # Add 10% margin
        
        # Calculate target length
        target_length = int(np.ceil(duration * self.sampling_rate))
        
        # Interpolate to regular time grid
        signal = self._interpolate_signal(time, voltage, target_length, interpolation)
        
        return signal
    
    def _interpolate_signal(
        self,
        time: np.ndarray,
        voltage: np.ndarray,
        target_length: int,
        method: str = 'cubic'
    ) -> np.ndarray:
        """
        Interpolate signal to regular sampling grid.
        
        Args:
            time: Original time points
            voltage: Original voltage values
            target_length: Number of samples in output
            method: Interpolation method
            
        Returns:
            Resampled signal
        """
        # Sort by time
        sort_idx = np.argsort(time)
        time_sorted = time[sort_idx]
        voltage_sorted = voltage[sort_idx]
        
        # Remove duplicate times
        unique_idx = np.unique(time_sorted, return_index=True)[1]
        time_unique = time_sorted[unique_idx]
        voltage_unique = voltage_sorted[unique_idx]
        
        if len(time_unique) < 2:
            return np.zeros(target_length)
        
        # Create interpolation function
        if method == 'cubic' and len(time_unique) >= 4:
            f = interp1d(time_unique, voltage_unique, kind='cubic', fill_value='extrapolate')
        elif method == 'quadratic' and len(time_unique) >= 3:
            f = interp1d(time_unique, voltage_unique, kind='quadratic', fill_value='extrapolate')
        else:
            f = interp1d(time_unique, voltage_unique, kind='linear', fill_value='extrapolate')
        
        # Evaluate on regular grid
        time_grid = np.linspace(time_unique[0], time_unique[-1], target_length)
        signal = f(time_grid)
        
        return signal
    
    def reconstruct_multi_lead(
        self,
        lead_coordinates: list,
        image_height: int,
        image_width: int,
        calibration: Dict,
        duration: Optional[float] = None
    ) -> np.ndarray:
        """
        Reconstruct signals for multiple leads.
        
        Args:
            lead_coordinates: List of coordinate arrays, one per lead
            image_height: Image height
            image_width: Image width
            calibration: Calibration dict
            duration: Signal duration
            
        Returns:
            (num_leads, signal_length) array of signals
        """
        signals = []
        
        for coords in lead_coordinates:
            if coords is not None and len(coords) > 0:
                signal = self.reconstruct_signal(
                    coords, image_height, image_width, calibration, duration
                )
                signals.append(signal)
            else:
                # Placeholder if lead not extracted
                if signals:
                    signals.append(np.zeros_like(signals[0]))
                else:
                    signals.append(np.zeros(int(duration * self.sampling_rate)))
        
        if signals:
            # Ensure all signals have same length
            max_len = max(len(s) for s in signals)
            signals_padded = []
            for s in signals:
                if len(s) < max_len:
                    pad = np.zeros(max_len - len(s))
                    signals_padded.append(np.concatenate([s, pad]))
                else:
                    signals_padded.append(s[:max_len])
            
            return np.array(signals_padded)
        
        return np.array([])


def smooth_signal(signal: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Apply Savitzky-Golay filter for smoothing"""
    from scipy.signal import savgol_filter
    
    if len(signal) < window_size:
        return signal
    
    # Ensure window size is odd and less than length
    if window_size % 2 == 0:
        window_size += 1
    window_size = min(window_size, len(signal) - 1)
    if window_size % 2 == 0:
        window_size -= 1
    
    if window_size < 3:
        return signal
    
    return savgol_filter(signal, window_size, polyorder=2)


def denoise_signal(signal: np.ndarray, method: str = 'wavelet') -> np.ndarray:
    """Denoise signal using wavelet or other methods"""
    
    if method == 'wavelet':
        try:
            import pywt
            coeffs = pywt.wavedec(signal, 'db4', level=3)
            # Threshold
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745
            thresh = sigma * np.sqrt(2 * np.log(len(signal)))
            coeffs = [pywt.threshold(c, thresh) for c in coeffs]
            return pywt.waverec(coeffs, 'db4')[:len(signal)]
        except ImportError:
            pass
    
    # Fallback: median filter
    from scipy.ndimage import median_filter
    return median_filter(signal, size=3)
