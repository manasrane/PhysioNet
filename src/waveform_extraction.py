"""
Waveform Extraction Module
Converts ECG image to pixel coordinates representing the signal path.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from scipy.ndimage import label, center_of_mass
from skimage.morphology import skeletonize
from scipy.interpolate import interp1d


class WaveformExtractor:
    """
    Extracts waveform coordinates from ECG image.
    Supports both segmentation-based and direct extraction methods.
    """
    
    def __init__(self, min_trace_length=100):
        """
        Args:
            min_trace_length: Minimum number of pixels for valid trace
        """
        self.min_trace_length = min_trace_length
    
    def extract_from_segmentation_mask(self, mask: np.ndarray) -> List[np.ndarray]:
        """
        Extract waveform coordinates from binary segmentation mask.
        
        Args:
            mask: Binary image (0-255) where trace is white (255)
            
        Returns:
            List of arrays: each array is (N, 2) with (x, y) coordinates
        """
        if mask.dtype != np.uint8:
            mask = (mask * 255).astype(np.uint8)
        
        # Normalize to 0-1
        binary = mask // 255
        
        # Skeletonize to get centerline
        skeleton = skeletonize(binary)
        
        # Extract coordinates from skeleton
        coords = np.argwhere(skeleton > 0)  # (y, x)
        
        if len(coords) < self.min_trace_length:
            return []
        
        # Convert (y, x) to (x, y)
        coords = coords[:, [1, 0]].astype(np.float32)
        
        # Sort by x coordinate
        coords = coords[np.argsort(coords[:, 0])]
        
        # Split into connected components if needed
        traces = self._split_traces(coords)
        
        return traces
    
    def extract_from_binary_image(self, binary: np.ndarray) -> List[np.ndarray]:
        """
        Extract waveform from binary image using morphological processing.
        
        Args:
            binary: Binary image (0-255)
            
        Returns:
            List of waveform traces as (N, 2) coordinate arrays
        """
        if binary.dtype != np.uint8:
            binary = (binary * 255).astype(np.uint8)
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Thinning to extract centerline
        normalized = cleaned // 255
        skeleton = skeletonize(normalized)
        
        # Extract coordinates
        coords = np.argwhere(skeleton > 0)
        
        if len(coords) < self.min_trace_length:
            return []
        
        # Convert to (x, y)
        coords = coords[:, [1, 0]].astype(np.float32)
        coords = coords[np.argsort(coords[:, 0])]
        
        traces = self._split_traces(coords)
        
        return traces
    
    def _split_traces(self, coords: np.ndarray, max_gap=50) -> List[np.ndarray]:
        """
        Split coordinates into separate traces based on gaps.
        
        Args:
            coords: (N, 2) array of (x, y) coordinates
            max_gap: Maximum allowed gap before splitting
            
        Returns:
            List of coordinate arrays
        """
        if len(coords) == 0:
            return []
        
        traces = []
        current_trace = [coords[0]]
        
        for i in range(1, len(coords)):
            dist = np.sqrt(np.sum((coords[i] - coords[i-1]) ** 2))
            
            if dist <= max_gap:
                current_trace.append(coords[i])
            else:
                if len(current_trace) >= self.min_trace_length:
                    traces.append(np.array(current_trace))
                current_trace = [coords[i]]
        
        if len(current_trace) >= self.min_trace_length:
            traces.append(np.array(current_trace))
        
        return traces
    
    def extract_centerline(self, coords: np.ndarray, window_size=11) -> np.ndarray:
        """
        Extract centerline from cloud of coordinates using local regression.
        
        Args:
            coords: (N, 2) array of (x, y) coordinates (possibly from edge pixels)
            window_size: Size of local window for regression
            
        Returns:
            (M, 2) centerline coordinates
        """
        if len(coords) < window_size:
            return coords
        
        # Sort by x
        coords = coords[np.argsort(coords[:, 0])]
        
        # Extract unique x positions
        unique_x = np.unique(coords[:, 0])
        centerline = []
        
        for x in unique_x:
            # Get all y values at this x
            mask = np.abs(coords[:, 0] - x) < 1e-6
            y_vals = coords[mask, 1]
            
            if len(y_vals) > 0:
                # Use median y as centerline
                y_center = np.median(y_vals)
                centerline.append([x, y_center])
        
        return np.array(centerline, dtype=np.float32)
    
    def smooth_trace(self, coords: np.ndarray, method='cubic', smoothing=0.0) -> np.ndarray:
        """
        Smooth extracted trace using spline interpolation.
        
        Args:
            coords: (N, 2) coordinate array
            method: 'linear', 'cubic', 'quadratic'
            smoothing: Smoothing factor for spline
            
        Returns:
            Smoothed (N, 2) coordinates
        """
        if len(coords) < 4:
            return coords
        
        x = coords[:, 0]
        y = coords[:, 1]
        
        # Remove duplicate x values
        unique_idx = np.unique(x, return_index=True)[1]
        x_unique = x[unique_idx]
        y_unique = y[unique_idx]
        
        if len(x_unique) < 4:
            return coords
        
        # Interpolate
        if method == 'cubic' and len(x_unique) >= 4:
            f = interp1d(x_unique, y_unique, kind='cubic', fill_value='extrapolate')
        elif method == 'quadratic' and len(x_unique) >= 3:
            f = interp1d(x_unique, y_unique, kind='quadratic', fill_value='extrapolate')
        else:
            f = interp1d(x_unique, y_unique, kind='linear', fill_value='extrapolate')
        
        # Evaluate on finer grid
        x_smooth = np.linspace(x_unique[0], x_unique[-1], len(x_unique) * 2)
        y_smooth = f(x_smooth)
        
        return np.column_stack([x_smooth, y_smooth])
    
    def denoise_trace(self, coords: np.ndarray, window_size=5) -> np.ndarray:
        """
        Denoise trace using median filtering.
        
        Args:
            coords: (N, 2) coordinate array
            window_size: Size of median filter window
            
        Returns:
            Denoised coordinates
        """
        from scipy.ndimage import median_filter
        
        denoised_y = median_filter(coords[:, 1], size=window_size)
        
        return np.column_stack([coords[:, 0], denoised_y])
    
    def interpolate_to_length(self, coords: np.ndarray, target_length: int) -> np.ndarray:
        """
        Interpolate trace to exact target length.
        
        Args:
            coords: (N, 2) coordinate array
            target_length: Desired number of samples
            
        Returns:
            (target_length, 2) interpolated coordinates
        """
        if len(coords) < 2:
            return coords
        
        # Parametric interpolation along arc length
        x = coords[:, 0]
        y = coords[:, 1]
        
        # Arc length
        dx = np.diff(x)
        dy = np.diff(y)
        arc = np.concatenate([[0], np.cumsum(np.sqrt(dx**2 + dy**2))])
        
        # Interpolate
        f_x = interp1d(arc, x, kind='cubic', fill_value='extrapolate')
        f_y = interp1d(arc, y, kind='cubic', fill_value='extrapolate')
        
        # New parametric values
        arc_new = np.linspace(arc[0], arc[-1], target_length)
        
        x_new = f_x(arc_new)
        y_new = f_y(arc_new)
        
        return np.column_stack([x_new, y_new])


class MultiLeadExtractor:
    """
    Extracts multiple leads from a single ECG image.
    Assumes leads are stacked vertically or in known positions.
    """
    
    def __init__(self, num_leads=12, vertical_stack=True):
        """
        Args:
            num_leads: Number of ECG leads to extract
            vertical_stack: If True, leads are stacked vertically
        """
        self.num_leads = num_leads
        self.vertical_stack = vertical_stack
        self.extractor = WaveformExtractor()
    
    def extract_leads(self, binary_mask: np.ndarray) -> List[np.ndarray]:
        """
        Extract all leads from segmentation mask.
        
        Args:
            binary_mask: Binary segmentation of all leads (0-255)
            
        Returns:
            List of lead traces (each is (N, 2) coordinates)
        """
        height, width = binary_mask.shape[:2]
        leads = []
        
        if self.vertical_stack:
            # Split vertically
            lead_height = height // self.num_leads
            
            for i in range(self.num_leads):
                y_start = i * lead_height
                y_end = (i + 1) * lead_height if i < self.num_leads - 1 else height
                
                lead_region = binary_mask[y_start:y_end, :]
                
                traces = self.extractor.extract_from_binary_image(lead_region)
                
                if traces:
                    # Adjust y coordinates back to full image
                    trace = traces[0]  # Take largest trace
                    trace[:, 1] += y_start
                    leads.append(trace)
                else:
                    leads.append(None)
        else:
            # Try to detect leads using connected components
            leads = self._extract_leads_connected_components(binary_mask)
        
        return leads
    
    def _extract_leads_connected_components(self, binary_mask: np.ndarray) -> List[Optional[np.ndarray]]:
        """Extract leads using connected component analysis"""
        if binary_mask.dtype != np.uint8:
            binary_mask = (binary_mask * 255).astype(np.uint8)
        
        labeled, num_features = label(binary_mask // 255)
        
        # Get components
        components = []
        for comp_id in range(1, num_features + 1):
            comp_mask = (labeled == comp_id)
            coords = np.argwhere(comp_mask)
            
            if len(coords) > 100:  # Minimum size
                # Convert to (x, y)
                coords = coords[:, [1, 0]].astype(np.float32)
                components.append(coords)
        
        # Sort by y position (top to bottom)
        if components:
            components.sort(key=lambda c: c[:, 1].min())
        
        # Ensure we have exactly num_leads
        while len(components) < self.num_leads:
            components.append(None)
        
        return components[:self.num_leads]
