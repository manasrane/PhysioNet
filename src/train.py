"""
Training script for ECG waveform extraction models.
Supports both segmentation and regression approaches.
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from pathlib import Path
import logging
from typing import Tuple, Dict
import json
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingConfig:
    """Training configuration"""
    
    def __init__(self):
        self.epochs = 50
        self.batch_size = 16
        self.learning_rate = 1e-3
        self.weight_decay = 1e-5
        self.gradient_clip = 1.0
        self.warmup_epochs = 2
        self.patience = 10
        self.save_dir = Path('checkpoints')
        self.log_interval = 10
        self.val_interval = 1


class Trainer:
    """Base trainer class"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.config.save_dir.mkdir(exist_ok=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.history = {'train_loss': [], 'val_loss': []}
    
    def train_epoch(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion,
        epoch: int
    ) -> float:
        """
        Train one epoch.
        
        Returns:
            Average loss for epoch
        """
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.gradient_clip)
            
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % self.config.log_interval == 0:
                avg_loss = total_loss / num_batches
                logger.info(
                    f"Epoch {epoch} [{batch_idx + 1}/{len(train_loader)}] "
                    f"Loss: {avg_loss:.6f}"
                )
        
        return total_loss / num_batches
    
    def validate(
        self,
        model: torch.nn.Module,
        val_loader: DataLoader,
        criterion
    ) -> float:
        """
        Validate model.
        
        Returns:
            Average validation loss
        """
        model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                outputs = model(images)
                loss = criterion(outputs, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def fit(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion,
        optimizer: optim.Optimizer,
        scheduler=None
    ):
        """
        Full training loop.
        """
        logger.info(f"Starting training on {self.device}")
        logger.info(f"Config: {vars(self.config)}")
        
        for epoch in range(self.config.epochs):
            # Train
            train_loss = self.train_epoch(model, train_loader, optimizer, criterion, epoch)
            self.history['train_loss'].append(train_loss)
            
            # Validate
            if (epoch + 1) % self.config.val_interval == 0:
                val_loss = self.validate(model, val_loader, criterion)
                self.history['val_loss'].append(val_loss)
                
                logger.info(
                    f"Epoch {epoch}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}"
                )
                
                # Early stopping and checkpointing
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.patience_counter = 0
                    self._save_checkpoint(model, optimizer, epoch, val_loss)
                    logger.info(f"✓ Saved best model (val_loss: {val_loss:.6f})")
                else:
                    self.patience_counter += 1
                
                if self.patience_counter >= self.config.patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
            
            # Learning rate scheduling
            if scheduler is not None:
                scheduler.step()
        
        # Save final history
        self._save_history()
    
    def _save_checkpoint(self, model, optimizer, epoch, loss):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'loss': loss,
            'timestamp': datetime.now().isoformat()
        }
        path = self.config.save_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        torch.save(checkpoint, path)
    
    def _save_history(self):
        """Save training history"""
        path = self.config.save_dir / 'history.json'
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)


def create_segmentation_trainer() -> Trainer:
    """Create trainer configured for segmentation task"""
    config = TrainingConfig()
    config.epochs = 100
    config.batch_size = 32
    config.learning_rate = 2e-3
    return Trainer(config)


def create_regression_trainer() -> Trainer:
    """Create trainer configured for regression task"""
    config = TrainingConfig()
    config.epochs = 50
    config.batch_size = 16
    config.learning_rate = 1e-3
    config.patience = 15
    return Trainer(config)


def create_optimizer(
    model: torch.nn.Module,
    optimizer_type: str = 'adamw',
    lr: float = 1e-3,
    weight_decay: float = 1e-5
) -> optim.Optimizer:
    """
    Create optimizer.
    
    Args:
        model: PyTorch model
        optimizer_type: 'adam', 'adamw', 'sgd'
        lr: Learning rate
        weight_decay: L2 regularization
        
    Returns:
        Optimizer instance
    """
    if optimizer_type.lower() == 'adamw':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type.lower() == 'adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type.lower() == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")


def create_scheduler(optimizer, scheduler_type='cosine', epochs=50):
    """Create learning rate scheduler"""
    if scheduler_type == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_type == 'step':
        return optim.lr_scheduler.StepLR(optimizer, step_size=epochs // 3, gamma=0.1)
    elif scheduler_type == 'exponential':
        return optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    else:
        return None


# Example training script
if __name__ == '__main__':
    from src.models.segmentation import UNet, CombinedSegmentationLoss
    
    # Configuration
    config = TrainingConfig()
    config.epochs = 50
    config.batch_size = 16
    config.learning_rate = 2e-3
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(in_channels=1, out_channels=1).to(device)
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, 'adamw', config.learning_rate)
    scheduler = create_scheduler(optimizer, 'cosine', config.epochs)
    
    # Loss function
    criterion = CombinedSegmentationLoss(bce_weight=0.5, dice_weight=0.5)
    
    # Create trainer
    trainer = Trainer(config)
    
    logger.info("Training configured. Load data and call trainer.fit()")
