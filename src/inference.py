"""
Inference pipeline for ECG digitization.
End-to-end pipeline from image to ECG signal.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import logging

from src.preprocess import ECGImagePreprocessor, adaptive_binarize
from src.waveform_extraction import WaveformExtractor, MultiLeadExtractor
from src.reconstruction import SignalReconstructor, CalibrationExtractor

logger = logging.getLogger(__name__)


class ECGInferencePipeline:
    """
    Complete pipeline for ECG image digitization.
    """
    
    def __init__(
        self,
        segmentation_model: Optional[torch.nn.Module] = None,
        regression_model: Optional[torch.nn.Module] = None,
        device: str = 'cpu',
        approach: str = 'segmentation'
    ):
        """
        Initialize inference pipeline.
        
        Args:
            segmentation_model: U-Net model for trace extraction
            regression_model: ResNet model for direct signal prediction
            device: 'cpu' or 'cuda'
            approach: 'segmentation', 'regression', or 'ensemble'
        """
        self.device = torch.device(device)
        self.segmentation_model = segmentation_model
        self.regression_model = regression_model
        self.approach = approach
        
        self.preprocessor = ECGImagePreprocessor()
        self.waveform_extractor = WaveformExtractor()
        self.multi_lead_extractor = MultiLeadExtractor(num_leads=12)
        self.reconstructor = SignalReconstructor(sampling_rate=500)
        self.calibration_extractor = CalibrationExtractor()
        
        if segmentation_model:
            self.segmentation_model.to(device).eval()
        if regression_model:
            self.regression_model.to(device).eval()
    
    def infer_from_image_path(
        self,
        image_path: str,
        return_intermediate: bool = False
    ) -> Dict:
        """
        End-to-end inference from image file.
        
        Args:
            image_path: Path to ECG image
            return_intermediate: Whether to return intermediate results
            
        Returns:
            Dict with reconstructed signals and metadata
        """
        image = cv2.imread(image_path)
        
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        return self.infer_from_array(image, return_intermediate=return_intermediate)
    
    def infer_from_array(
        self,
        image: np.ndarray,
        return_intermediate: bool = False
    ) -> Dict:
        """
        End-to-end inference from image array.
        
        Args:
            image: BGR or grayscale image
            return_intermediate: Whether to return intermediate results
            
        Returns:
            Dict with signals and metadata
        """
        results = {
            'success': False,
            'signals': None,
            'metadata': {}
        }
        
        try:
            # Step 1: Preprocessing
            image_height, image_width = image.shape[:2]
            preprocessed = self.preprocessor.preprocess(image)
            
            # Step 2: Calibration detection
            calibration = self.calibration_extractor.extract_from_grid(
                self.preprocessor.detect_calibration_grid(image)
            )
            
            if self.approach == 'segmentation':
                signals = self._infer_segmentation(preprocessed, image_height, image_width, calibration)
            elif self.approach == 'regression':
                signals = self._infer_regression(preprocessed)
            else:  # ensemble
                seg_signals = self._infer_segmentation(preprocessed, image_height, image_width, calibration)
                reg_signals = self._infer_regression(preprocessed)
                signals = self._ensemble_predictions(seg_signals, reg_signals)
            
            results['signals'] = signals
            results['success'] = True
            results['metadata'] = {
                'image_shape': image.shape,
                'calibration': calibration,
                'approach': self.approach
            }
            
            if return_intermediate:
                results['preprocessed'] = preprocessed
                results['calibration'] = calibration
            
        except Exception as e:
            logger.error(f"Inference failed: {str(e)}")
            results['error'] = str(e)
        
        return results
    
    def _infer_segmentation(
        self,
        preprocessed: np.ndarray,
        image_height: int,
        image_width: int,
        calibration: Dict
    ) -> np.ndarray:
        """
        Infer using segmentation approach.
        
        Returns:
            (num_leads, signal_length) signal array
        """
        if self.segmentation_model is None:
            raise ValueError("Segmentation model not loaded")
        
        # Prepare input
        if preprocessed.dtype == np.float32:
            preprocessed = (preprocessed * 255).astype(np.uint8)
        
        img_tensor = torch.from_numpy(preprocessed[np.newaxis, np.newaxis, :, :]).float().to(self.device)
        
        # Forward pass
        with torch.no_grad():
            logits = self.segmentation_model(img_tensor)
            mask = torch.sigmoid(logits) > 0.5
            mask = mask[0, 0].cpu().numpy().astype(np.uint8) * 255
        
        # Extract waveforms from mask
        lead_coords = self.multi_lead_extractor.extract_leads(mask)
        
        # Reconstruct signals
        signals = self.reconstructor.reconstruct_multi_lead(
            lead_coords, image_height, image_width, calibration
        )
        
        return signals
    
    def _infer_regression(self, preprocessed: np.ndarray) -> np.ndarray:
        """
        Infer using direct regression approach.
        
        Returns:
            (num_leads, signal_length) signal array
        """
        if self.regression_model is None:
            raise ValueError("Regression model not loaded")
        
        # Prepare input
        if preprocessed.dtype == np.float32:
            img_array = (preprocessed * 255).astype(np.uint8)
        else:
            img_array = preprocessed
        
        img_tensor = torch.from_numpy(img_array[np.newaxis, np.newaxis, :, :]).float().to(self.device)
        
        # Forward pass
        with torch.no_grad():
            outputs = self.regression_model(img_tensor)
            signals = outputs[0].cpu().numpy()  # (num_leads, signal_length)
        
        return signals
    
    def _ensemble_predictions(
        self,
        seg_signals: np.ndarray,
        reg_signals: np.ndarray,
        seg_weight: float = 0.5
    ) -> np.ndarray:
        """
        Ensemble predictions from two approaches.
        
        Args:
            seg_signals: (num_leads, signal_length)
            reg_signals: (num_leads, signal_length)
            seg_weight: Weight for segmentation approach
            
        Returns:
            Ensembled signals
        """
        # Ensure same shape
        min_len = min(seg_signals.shape[1], reg_signals.shape[1])
        seg_signals = seg_signals[:, :min_len]
        reg_signals = reg_signals[:, :min_len]
        
        # Weighted average
        ensembled = seg_weight * seg_signals + (1 - seg_weight) * reg_signals
        
        return ensembled


class BatchInference:
    """
    Batch inference helper for processing multiple images.
    """
    
    def __init__(self, pipeline: ECGInferencePipeline, batch_size: int = 8):
        self.pipeline = pipeline
        self.batch_size = batch_size
    
    def infer_batch(self, image_paths: List[str]) -> List[Dict]:
        """
        Process batch of images.
        
        Args:
            image_paths: List of paths to ECG images
            
        Returns:
            List of result dicts
        """
        results = []
        
        for i, path in enumerate(image_paths):
            logger.info(f"Processing {i+1}/{len(image_paths)}: {path}")
            
            try:
                result = self.pipeline.infer_from_image_path(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed on {path}: {str(e)}")
                results.append({'success': False, 'error': str(e)})
        
        return results


def create_inference_pipeline(
    segmentation_checkpoint: Optional[str] = None,
    regression_checkpoint: Optional[str] = None,
    approach: str = 'segmentation',
    device: str = 'cpu'
) -> ECGInferencePipeline:
    """
    Create inference pipeline with loaded models.
    
    Args:
        segmentation_checkpoint: Path to U-Net checkpoint
        regression_checkpoint: Path to ResNet checkpoint
        approach: Which approach to use
        device: 'cpu' or 'cuda'
        
    Returns:
        Initialized pipeline
    """
    seg_model = None
    reg_model = None
    
    if segmentation_checkpoint and approach in ['segmentation', 'ensemble']:
        from src.models.segmentation import UNet
        seg_model = UNet(in_channels=1, out_channels=1)
        checkpoint = torch.load(segmentation_checkpoint, map_location=device)
        seg_model.load_state_dict(checkpoint['model_state'])
    
    if regression_checkpoint and approach in ['regression', 'ensemble']:
        from src.models.regression import MultiLeadRegressor
        reg_model = MultiLeadRegressor(signal_length=5000, num_leads=12)
        checkpoint = torch.load(regression_checkpoint, map_location=device)
        reg_model.load_state_dict(checkpoint['model_state'])
    
    return ECGInferencePipeline(
        segmentation_model=seg_model,
        regression_model=reg_model,
        device=device,
        approach=approach
    )


# Example usage
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    # Create pipeline with loaded models
    pipeline = create_inference_pipeline(
        approach='segmentation',
        device='cpu'
    )
    
    # Run inference
    # result = pipeline.infer_from_image_path('path/to/ecg_image.jpg')
    # signals = result['signals']  # (num_leads, signal_length)
    
    print("Inference pipeline configured and ready.")
