# ECG Digitization Model Training Guide

## How Training Works

The training pipeline has 3 components:

### 1. **Configuration** (`TrainingConfig`)
Sets hyperparameters:
```python
config.epochs = 50           # Number of training loops
config.batch_size = 16       # Images per batch
config.learning_rate = 1e-3  # How fast model learns
config.patience = 10         # Early stopping after 10 epochs no improvement
```

### 2. **Trainer** (`Trainer` class)
Orchestrates the training loop:
- **train_epoch()**: Processes one batch, computes loss, updates weights
- **validate()**: Tests on validation set
- **fit()**: Runs all epochs with early stopping

### 3. **Model + Loss Function**
- **Model**: UNet (segmentation) or ResNet50 (regression)
- **Loss**: Dice+BCE (segmentation) or DTW+FFT (regression)
- **Optimizer**: AdamW with learning rate scheduling

---

## Training Commands

### Option 1: Segmentation Model (Waveform Detection)
```bash
python train_segmentation.py
```

**What it does:**
1. Loads ECG images
2. Creates UNet model
3. For each epoch:
   - Forward pass: Image → Binary mask
   - Compute loss: Compare to ground truth mask
   - Backward pass: Update weights
   - Validate on test set
4. Saves best model when loss improves
5. Stops early if no improvement for 10 epochs

**Progress output:**
```
Epoch 1 [10/100] Loss: 0.523450
Epoch 1 [20/100] Loss: 0.487321
...
Epoch 1 Validation Loss: 0.456789
```

### Option 2: Regression Model (Direct Signal Prediction)
```bash
python train_regression.py
```

**What it does:**
1. Loads ECG images
2. Creates ResNet50 model (12-lead output)
3. For each epoch:
   - Forward pass: Image → 12 signal arrays
   - Compute loss: DTW (temporal) + FFT (frequency)
   - Backward pass: Update weights
4. Saves checkpoints

---

## One-Liner Training (Command Line)

```bash
# Import and create trainer
python -c "from src.train import create_segmentation_trainer; \
trainer = create_segmentation_trainer(); \
print('Trainer ready. Load data and call: trainer.fit(model, train_loader, val_loader)')"
```

**What this does:**
- Imports the `create_segmentation_trainer` factory function
- Creates a trainer with predefined hyperparameters
- Prints confirmation

This doesn't actually train yet - it just sets up the trainer. You still need to:
1. Load training data into DataLoaders
2. Create the model
3. Call `trainer.fit()`

---

## Complete Training Example

```python
from src.train import TrainingConfig, Trainer, create_optimizer, create_scheduler
from src.models.segmentation import UNet, CombinedSegmentationLoss
from torch.utils.data import DataLoader
import torch

# 1. Configuration
config = TrainingConfig()
config.epochs = 50
config.batch_size = 16
config.learning_rate = 1e-3

# 2. Model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet(in_channels=1, out_channels=1).to(device)

# 3. Optimizer & Scheduler
optimizer = create_optimizer(model, 'adamw', config.learning_rate)
scheduler = create_scheduler(optimizer, 'cosine', config.epochs)

# 4. Loss function
criterion = CombinedSegmentationLoss(bce_weight=0.5, dice_weight=0.5)

# 5. Data loaders (you need to create these from your data)
train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config.batch_size)

# 6. Trainer
trainer = Trainer(config)

# 7. Train!
trainer.fit(model, train_loader, val_loader, optimizer, criterion, scheduler)

# 8. Load best model
best_model = torch.load('checkpoints/best_model.pth')
```

---

## Key Concepts

### **Training Loop (1 Epoch)**
```
For each batch in training data:
  1. Load images & masks
  2. Forward pass: model(image) → prediction
  3. Compute loss: |prediction - ground_truth|
  4. Backward pass: compute gradients
  5. Gradient clipping: prevent exploding gradients
  6. Optimizer step: update weights
  7. Log loss every 10 batches
```

### **Validation**
After each epoch:
```
For each batch in validation data:
  1. Load images & masks
  2. Forward pass (no backprop)
  3. Compute loss
  4. Average validation loss
```

### **Early Stopping**
If validation loss doesn't improve for 10 epochs:
- Stop training early
- Load best weights from epoch with lowest loss
- Saves computational time

### **Checkpointing**
Automatically saves:
- `best_model.pth` - Best weights so far
- `model_epoch_N.pth` - Checkpoint every epoch (optional)

---

## Training Tips

1. **Start with small dataset** (e.g., 10 images) to verify pipeline works
2. **Monitor GPU usage**: `nvidia-smi` (should see GPU memory increasing)
3. **Check loss decreasing**: If loss increases, learning rate too high
4. **Use validation loss** to determine overfitting (if val loss increases while train loss decreases)
5. **Save checkpoints** every N epochs (default: every best epoch)

---

## What Gets Learned?

The model learns to:

**Segmentation (UNet)**:
- Detect thin black ECG traces on white grid paper
- Create binary masks (1 = trace, 0 = background)
- Suppress noise and grid artifacts

**Regression (ResNet50)**:
- Map image → 12 ECG signals
- Extract voltage values directly
- Calibrate to physical units (mV)

---

## Expected Results

**Good training:**
```
Epoch 1: Train Loss: 0.523 | Val Loss: 0.498
Epoch 2: Train Loss: 0.421 | Val Loss: 0.412 ✓ (improved)
Epoch 3: Train Loss: 0.345 | Val Loss: 0.367 ✓ (improved)
...
Epoch 25: Train Loss: 0.045 | Val Loss: 0.089 ✓ (improved)
Epoch 26: Train Loss: 0.042 | Val Loss: 0.091   (no improve, patience++)
Epoch 35: Train Loss: 0.038 | Val Loss: 0.091   (no improve, patience=10 → STOP)
```

**Result**: Model saved at Epoch 25 (best validation loss)
