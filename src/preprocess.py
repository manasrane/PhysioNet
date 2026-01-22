"""
ECG Image Preprocessing Module
Handles grid removal, perspective correction, normalization, and standardization.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from skimage import exposure


class ECGImagePreprocessor:
    """
    Preprocesses ECG images to prepare for waveform extraction.
    
    Tasks:
    - Grid removal / grid suppression
    - Perspective correction
    - Brightness/contrast normalization
    - Adaptive histogram equalization
    """
    
    def __init__(self, target_width: int = 1280, target_height: int = 960):
        """
        Initialize preprocessor.
        
        Args:
            target_width: Target output width
            target_height: Target output height
        """
        self.target_width = target_width
        self.target_height = target_height
    
    def preprocess(self, image: np.ndarray, apply_grid_removal: bool = True) -> np.ndarray:
        """
        Full preprocessing pipeline.
        
        Args:
            image: Input image (BGR or grayscale)
            apply_grid_removal: Whether to attempt grid removal
            
        Returns:
            Preprocessed image (normalized, grid-reduced)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Grid removal (optional)
        if apply_grid_removal:
            enhanced = self._remove_gridlines(enhanced)
        
        # Normalize to [0, 1]
        normalized = enhanced.astype(np.float32) / 255.0
        
        # Resize to target dimensions
        resized = cv2.resize(
            (normalized * 255).astype(np.uint8),
            (self.target_width, self.target_height),
            interpolation=cv2.INTER_CUBIC
        )
        
        return resized.astype(np.float32) / 255.0
    
    def _remove_gridlines(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """
        Attempt to suppress gridlines using morphological operations.
        
        Args:
            image: Grayscale image
            kernel_size: Size of morphological kernel
            
        Returns:
            Image with reduced grid visibility
        """
        # Detect strong horizontal and vertical lines
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size * 2, 1))
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_size * 2))
        
        # Dilate to enhance grid
        dilated_h = cv2.dilate(image, kernel_h, iterations=1)
        dilated_v = cv2.dilate(image, kernel_v, iterations=1)
        
        # Combine and subtract from original
        grid_mask = cv2.max(dilated_h, dilated_v)
        
        # Apply morphological closing to fill gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        grid_mask = cv2.morphologyEx(grid_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # Reduce grid by weighted subtraction (gentle approach)
        result = image.astype(np.float32) - 0.15 * (grid_mask.astype(np.float32) / 255.0) * 255.0
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def detect_calibration_grid(self, image: np.ndarray) -> Optional[dict]:
        """
        Detect calibration grid to determine pixel-to-mV and pixel-to-time mapping.
        
        Returns:
            Dict with grid spacing info or None if not detected
        """
        gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply threshold
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        # Detect lines using Hough
        lines = cv2.HoughLinesP(binary, 1, np.pi / 180, 100, minLineLength=50, maxLineGap=10)
        
        if lines is None:
            return None
        
        horizontal_spacings = []
        vertical_spacings = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Check if line is more horizontal or vertical
            if abs(y2 - y1) < 5:  # Horizontal
                horizontal_spacings.append(abs(x2 - x1))
            elif abs(x2 - x1) < 5:  # Vertical
                vertical_spacings.append(abs(y2 - y1))
        
        if not horizontal_spacings or not vertical_spacings:
            return None
        
        # Calculate median spacing
        h_spacing = np.median(horizontal_spacings)
        v_spacing = np.median(vertical_spacings)
        
        return {
            'horizontal_spacing_px': h_spacing,
            'vertical_spacing_px': v_spacing,
            'grid_detected': True
        }
    
    def perspective_correction(self, image: np.ndarray) -> np.ndarray:
        """
        Attempt perspective correction using corner detection.
        
        Args:
            image: Input image
            
        Returns:
            Perspective-corrected image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Detect corners using Harris
        corners = cv2.cornerHarris(gray, 2, 3, 0.04)
        corners_norm = cv2.normalize(corners, None)
        
        # Get corner coordinates
        corner_coords = np.argwhere(corners_norm > 0.5)
        
        if len(corner_coords) < 4:
            return image
        
        # Use the extreme corners
        top_left = corner_coords[np.lexsort((corner_coords[:, 1], corner_coords[:, 0]))][0]
        top_right = corner_coords[np.lexsort((corner_coords[:, 1], -corner_coords[:, 1]))][0]
        bottom_left = corner_coords[np.lexsort((-corner_coords[:, 0], corner_coords[:, 1]))][0]
        bottom_right = corner_coords[np.lexsort((-corner_coords[:, 0], -corner_coords[:, 1]))][0]
        
        # Define destination points
        src_pts = np.array([top_left, top_right, bottom_left, bottom_right], dtype=np.float32)
        dst_pts = np.array([
            [0, 0],
            [gray.shape[1] - 1, 0],
            [0, gray.shape[0] - 1],
            [gray.shape[1] - 1, gray.shape[0] - 1]
        ], dtype=np.float32)
        
        # Get perspective transformation matrix
        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        
        # Apply perspective transformation
        if len(image.shape) == 3:
            warped = cv2.warpPerspective(image, matrix, (gray.shape[1], gray.shape[0]))
        else:
            warped = cv2.warpPerspective(gray, matrix, (gray.shape[1], gray.shape[0]))
        
        return warped


def binarize_ecg_trace(image: np.ndarray, threshold: int = 127) -> np.ndarray:
    """
    Binarize ECG image to separate trace from background.
    
    Args:
        image: Preprocessed grayscale image (0-255)
        threshold: Binarization threshold
        
    Returns:
        Binary image (0-255)
    """
    if image.dtype == np.float32:
        image = (image * 255).astype(np.uint8)
    
    _, binary = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
    
    return binary


def adaptive_binarize(image: np.ndarray, block_size: int = 21) -> np.ndarray:
    """
    Adaptive thresholding for varying lighting.
    
    Args:
        image: Grayscale image
        block_size: Size of neighborhood area (must be odd)
        
    Returns:
        Binary image
    """
    if image.dtype == np.float32:
        image = (image * 255).astype(np.uint8)
    
    binary = cv2.adaptiveThreshold(
        image, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size, 2
    )
    
    return binary
