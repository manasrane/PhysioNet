# PhysioNet ECG Image Digitization Challenge

**Competition-Ready Solution for Reconstructing ECG Signals from Images**

This repository implements a comprehensive, multi-stage approach to digitize ECG recordings from images, converting 2D pixel data into accurate time-series signals suitable for modern ECG analyzers.

## 🎯 Challenge Overview

**Problem**: Given an ECG image (printed, photographed, scanned, or noisy), reconstruct the raw multichannel time-series ECG signals at correct voltage (mV) and sampling frequency.

**Key Constraints**:
- Multiple image formats (printed, photographed, damaged)
- Variable quality and distortions
- Incorrect perspective/rotation
- Grid lines and noise

**Goal**: Generate ECG signals that are:
- Voltage-accurate (mV)
- Temporally-aligned (sampling frequency)
- Correct signal duration
- Compatible with ECG analyzers

---

## 🧠 Approach: Three-Module Architecture

```
ECG Image
    ↓
[MODULE 1] Preprocessing → Remove grid, normalize, standardize
    ↓
[MODULE 2] Waveform Extraction → Segmentation or direct regression
    ↓
[MODULE 3] Time-Series Reconstruction → pixel→(mV, time), resample
    ↓
Final ECG Signals
```

### Module 1: Image Preprocessing

**Tasks:**
- Grid removal / suppression
- Perspective correction
- Brightness/contrast normalization
- Adaptive histogram equalization (CLAHE)

**Key Methods:**
- OpenCV morphological operations
- Hough transforms for line detection
- Adaptive thresholding

**Output:** Clean, standardized grayscale image

### Module 2: Waveform Extraction

**Two Complementary Approaches:**

**Option A: Segmentation-Based (Recommended for robustness)**
1. U-Net semantic segmentation → binary mask of ECG trace
2. Skeletonization to extract centerline
3. Coordinate extraction: (x, y) pixel positions
4. Advantages: Interpretable, robust to distortion

**Option B: Direct Regression (Faster)**
1. ResNet50 backbone + dense head
2. Learn direct pixel→signal mapping
3. Multi-lead prediction simultaneously
4. Advantages: End-to-end, simpler pipeline

**Ensemble:** Combine both for maximum accuracy

### Module 3: Time-Series Reconstruction

**Pixel → Voltage Mapping:**
- Use grid spacing to calibrate: 1 large square ≈ 0.5 mV
- Convert y-pixel to voltage using reference line (typically image center)
- Formula: `voltage = (ref_y - y) * mV_per_pixel`

**Pixel → Time Mapping:**
- Standard ECG paper: 25 mm/sec, 0.2 sec per large square
- Convert x-pixel to time: `time = x_pixel * time_per_pixel`
- Standard sampling: 500 Hz

**Signal Reconstruction:**
1. Sort coordinates by x (time)
2. Interpolate to continuous curve (cubic spline)
3. Resample to exact number of samples: `target_length = fs * duration`
4. Apply optional smoothing/denoising

---

## 🏗️ Project Structure

```
physionet-ecg-image-digitization/
├── data/
│   ├── train/              # Training images
│   ├── test/               # Test images
│   └── *.csv              # Metadata
├── src/
│   ├── preprocess.py       # Image preprocessing
│   ├── waveform_extraction.py  # Trace extraction
│   ├── reconstruction.py   # Signal reconstruction
│   ├── train.py           # Training loop
│   ├── evaluate.py        # Metrics & evaluation
│   ├── inference.py       # Inference pipeline
│   └── models/
│       ├── segmentation.py # U-Net architecture
│       └── regression.py   # ResNet architecture
├── notebooks/
│   ├── 01_eda.ipynb       # Exploratory data analysis
│   ├── 02_preprocessing_demo.ipynb  # Preprocessing demo
│   ├── 03_training.ipynb  # Training walkthrough
│   └── 04_evaluation.ipynb # Evaluation & visualization
├── plots/                  # Visualization outputs
├── requirements.txt        # Dependencies
└── README.md              # This file
```

---

## 🔧 Installation & Setup

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (optional, for GPU training)
- 8GB+ RAM (16GB+ recommended)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Optional: GPU Setup

```bash
# For CUDA 11.x
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu11x
```

---

## 📊 Models & Architectures

### Segmentation: U-Net

**Architecture:**
- Input: (1, H, W) grayscale image
- Encoder: 4 down-sampling stages
- Decoder: 4 up-sampling stages with skip connections
- Output: (1, H, W) binary mask

**Key Features:**
- Batch normalization + ReLU
- Bilinear upsampling
- Combined BCE + Dice loss

```python
from src.models.segmentation import UNet
model = UNet(in_channels=1, out_channels=1)
```

### Regression: ResNet50 + FC

**Architecture:**
- Backbone: ResNet50 (feature extraction)
- Head: Dense layers (1024 → 512 → signal_length)
- Output: (num_leads, signal_length)

**Key Features:**
- Pretrained ImageNet weights (transfer learning)
- Batch normalization + Dropout
- Support for multi-lead prediction

```python
from src.models.regression import MultiLeadRegressor
model = MultiLeadRegressor(signal_length=5000, num_leads=12)
```

### Loss Functions

**Segmentation:**
```
L = 0.5 * BCE(pred, target) + 0.5 * Dice(pred, target)
```

**Regression (Combined):**
```
L = 0.5 * MSE + 0.2 * DTW + 0.15 * Smoothness + 0.15 * FrequencyDomain
```

---

## 🚀 Training

### Quick Start: Segmentation Training

```python
from src.train import TrainingConfig, Trainer, create_optimizer, create_scheduler
from src.models.segmentation import UNet, CombinedSegmentationLoss
import torch
from torch.utils.data import DataLoader

# Configuration
config = TrainingConfig()
config.epochs = 100
config.batch_size = 32
config.learning_rate = 2e-3

# Model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet(in_channels=1, out_channels=1).to(device)

# Optimizer & Scheduler
optimizer = create_optimizer(model, 'adamw', config.learning_rate)
scheduler = create_scheduler(optimizer, 'cosine', config.epochs)

# Loss
criterion = CombinedSegmentationLoss()

# Trainer
trainer = Trainer(config)
trainer.fit(model, train_loader, val_loader, criterion, optimizer, scheduler)
```

### Training Tips

**Data Augmentation:**
- Random rotation (±10°)
- Elastic distortion
- Gaussian blur
- Brightness/contrast adjustment
- Perspective transformation

**Learning Strategy:**
- Warmup: gradual increase first 2 epochs
- Cosine annealing scheduler
- Early stopping: patience=10
- Gradient clipping: max_norm=1.0

**Batch Strategy:**
- Segmentation: batch_size=32 (smaller images)
- Regression: batch_size=16 (full image)
- Mixed precision: Consider for speed

---

## 📈 Evaluation Metrics

The solution uses comprehensive metrics to evaluate ECG reconstruction quality:

| Metric | Purpose | Ideal Value |
|--------|---------|-------------|
| **RMSE** | Amplitude accuracy | Lower |
| **MAE** | Mean absolute error | Lower |
| **Pearson Correlation** | Shape similarity | > 0.95 |
| **DTW Distance** | Temporal alignment | Lower |
| **SNR (dB)** | Signal-to-noise ratio | Higher |
| **PSNR** | Peak SNR | Higher |
| **Frequency Correlation** | Spectral similarity | > 0.9 |
| **Waveform Consistency** | Feature preservation | > 0.85 |

```python
from src.evaluate import Evaluator

evaluator = Evaluator()
metrics = evaluator.evaluate_signal(predicted, target)
# Returns dict with all metrics

batch_stats = evaluator.evaluate_batch(pred_batch, target_batch)
# Returns mean/std/min/max for each metric
```

---

## 🎯 Inference: End-to-End Pipeline

```python
from src.inference import create_inference_pipeline

# Load models and create pipeline
pipeline = create_inference_pipeline(
    segmentation_checkpoint='checkpoints/checkpoint_epoch_050.pt',
    regression_checkpoint='checkpoints/regression_model.pt',
    approach='ensemble',  # or 'segmentation' or 'regression'
    device='cuda'
)

# Infer from image
result = pipeline.infer_from_image_path('path/to/ecg_image.jpg')

signals = result['signals']  # (num_leads=12, signal_length=5000)
metadata = result['metadata']  # Calibration info, shape, etc.
```

### Batch Processing

```python
from src.inference import BatchInference

batch_processor = BatchInference(pipeline, batch_size=16)
results = batch_processor.infer_batch(image_paths)

# Each result contains signals and metadata
```

---

## 📝 Submission Format

Kaggle expects predictions in specific format:

| Column | Description |
|--------|-------------|
| `id` | Sample ID |
| `lead` | ECG lead (0-11 for 12 leads) |
| `value` | Raw signal value (float) |

Generate submission:

```python
import pandas as pd

predictions = []
for sample_id, image_path in test_samples:
    result = pipeline.infer_from_image_path(image_path)
    signals = result['signals']  # (12, length)
    
    for lead_idx, signal in enumerate(signals):
        for sample_idx, value in enumerate(signal):
            predictions.append({
                'id': f"{sample_id}_{sample_idx}",
                'lead': lead_idx,
                'value': value
            })

submission = pd.DataFrame(predictions)
submission.to_csv('submission.csv', index=False)
```

---

## 🧪 Notebooks

### 1. `01_eda.ipynb` - Exploratory Data Analysis
- Load and visualize ECG images
- Analyze image properties (resolution, format, distortion)
- Examine grid patterns and calibration
- Study label distributions

### 2. `02_preprocessing_demo.ipynb` - Preprocessing Walkthrough
- Step-by-step preprocessing pipeline
- Grid detection and removal
- Perspective correction visualization
- Before/after comparison

### 3. `03_training.ipynb` - Training Guide
- Data loading and augmentation
- Model training loop
- Loss curves and metrics
- Checkpointing and resumption

### 4. `04_evaluation.ipynb` - Evaluation & Visualization
- Load trained models
- Run inference on test set
- Visualize predictions vs. ground truth
- Compute and plot metrics
- Generate publication-quality figures

---

## 🎨 Visualization & Analysis

Key visualization scripts:

```python
import matplotlib.pyplot as plt
import numpy as np

# Plot segmentation mask
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(preprocessed, cmap='gray')
axes[0].set_title('Preprocessed Image')
axes[1].imshow(mask, cmap='gray')
axes[1].set_title('Segmentation Mask')
axes[2].plot(extracted_coordinates[:, 0], extracted_coordinates[:, 1])
axes[2].set_title('Extracted Trace')
plt.tight_layout()
plt.show()

# Plot reconstructed signal
fig, axes = plt.subplots(12, 1, figsize=(12, 14))
for i in range(12):
    axes[i].plot(reconstructed_signals[i], label='Predicted')
    axes[i].plot(ground_truth_signals[i], label='Ground Truth', alpha=0.7)
    axes[i].set_ylabel(f'Lead {i}')
    axes[i].legend()
plt.tight_layout()
plt.show()
```

---

## 🔬 Advanced Topics

### Calibration Extraction

Automatically detect ECG grid to determine conversion factors:

```python
from src.preprocess import ECGImagePreprocessor
from src.reconstruction import CalibrationExtractor

preprocessor = ECGImagePreprocessor()
calibrator = CalibrationExtractor()

grid_info = preprocessor.detect_calibration_grid(image)
calibration = calibrator.extract_from_grid(grid_info)
# Returns: mV_per_pixel, time_per_pixel, sampling_rate
```

### Waveform Smoothing & Denoising

```python
from src.reconstruction import smooth_signal, denoise_signal

# Savitzky-Golay smoothing
smoothed = smooth_signal(signal, window_size=5)

# Wavelet denoising
denoised = denoise_signal(signal, method='wavelet')
```

### Dynamic Time Warping (DTW)

DTW-based loss handles temporal misalignment:

```python
from src.models.regression import DTWLoss

dtw_loss = DTWLoss(gamma=0.5)
loss_value = dtw_loss(predicted, target)  # Differentiable
```

---

## 🏆 Performance Benchmarks

Target metrics for competition placement:

| Rank | Pearson Corr | DTW (norm) | SNR (dB) |
|------|--------------|-----------|----------|
| 🥇 Top 10% | > 0.98 | < 0.05 | > 30 |
| 🥈 Top 30% | > 0.96 | < 0.10 | > 25 |
| 🥉 Top 50% | > 0.94 | < 0.15 | > 20 |

Current implementation targets: **> 0.96 Pearson correlation**

---

## 💡 Professional Tips for Competition Success

### Data Strategy
✔ Use stratified cross-validation (by image type, quality)  
✔ Data augmentation: rotation, perspective, noise, blur  
✔ Class balancing if certain lead types are underrepresented  

### Model Strategy
✔ Ensemble segmentation + regression for robustness  
✔ Use transfer learning (ImageNet pretraining)  
✔ Combine multiple loss functions (amplitude + temporal + frequency)  

### Inference Strategy
✔ Test-time augmentation (TTA) for better generalization  
✔ Multi-scale processing for varying image sizes  
✔ Post-processing: smoothing, artifact removal  

### Validation Strategy
✔ Visual inspection of predictions before submission  
✔ Ablation studies: test each component  
✔ Error analysis: which leads/samples are harder?  

---

## 🐛 Troubleshooting

### Issue: Poor segmentation mask
**Solution:** Adjust preprocessing thresholds, check grid removal intensity

### Issue: Temporal misalignment
**Solution:** Improve calibration detection, use DTW loss during training

### Issue: Voltage normalization
**Solution:** Ensure correct reference line detection, validate calibration

### Issue: Out of memory during training
**Solution:** Reduce batch size, use gradient accumulation, mixed precision

---

## 📚 References & Resources

**Key Papers:**
- U-Net: Ronneberger et al. (2015) - Medical image segmentation
- ResNet: He et al. (2016) - Deep residual learning
- DTW: Sakoe & Chiba (1978) - Temporal alignment

**Competition:**
- [Kaggle Competition](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/)
- [PhysioNet](https://physionet.org/)

**ECG Background:**
- Standard ECG paper: 25 mm/sec, 10 mm/mV
- 12-lead standard configuration
- Sampling typically 250-1000 Hz

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- [ ] 3D waveform extraction (if Z-axis available)
- [ ] Automatic lead identification
- [ ] Real-time inference optimization
- [ ] Mobile deployment
- [ ] Additional augmentation strategies

---

## 📄 License

This project is provided for educational and competition purposes.

---

## 👤 Author

Competition-ready ECG digitization framework built for PhysioNet challenge 2024.

---

## 🙋 Support

For questions or issues:
1. Check notebooks in `/notebooks/` for examples
2. Review docstrings in source code
3. Check Kaggle forum for common issues
4. Examine error logs in detail

**Happy digitizing! 🏥📊**
