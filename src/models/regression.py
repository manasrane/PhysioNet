"""
Direct Regression Model: ResNet50 + FC Layers
Predicts ECG signal directly from image
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNetRegressor(nn.Module):
    """
    ResNet50 backbone + Dense regression head for direct signal prediction.
    
    Input: (B, 3, H, W) or (B, 1, H, W) ECG image
    Output: (B, signal_length) continuous signal values
    """
    
    def __init__(self, signal_length=5000, pretrained=True, in_channels=1):
        super().__init__()
        
        self.signal_length = signal_length
        
        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=pretrained)
        
        # Adapt first layer if using single channel
        if in_channels == 1:
            self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.conv1.weight.data = resnet.conv1.weight.data.mean(dim=1, keepdim=True)
        else:
            self.conv1 = resnet.conv1
        
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        
        # Regression head
        self.fc1 = nn.Linear(resnet.fc.in_features, 1024)
        self.bn_fc = nn.BatchNorm1d(1024)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, signal_length)
    
    def forward(self, x):
        # Backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # Regression head
        x = self.fc1(x)
        x = self.bn_fc(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x


class MultiLeadRegressor(nn.Module):
    """
    ResNet50-based multi-lead ECG signal regressor.
    Predicts signals for all 12 leads simultaneously.
    
    Input: (B, 1, H, W)
    Output: (B, 12, signal_length) - one signal per lead
    """
    
    def __init__(self, signal_length=5000, num_leads=12, pretrained=True):
        super().__init__()
        
        self.signal_length = signal_length
        self.num_leads = num_leads
        
        # Shared ResNet backbone
        resnet = models.resnet50(pretrained=pretrained)
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.conv1.weight.data = resnet.conv1.weight.data.mean(dim=1, keepdim=True)
        
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        
        feature_dim = resnet.fc.in_features
        
        # Multi-lead regression heads (one per lead)
        self.lead_heads = nn.ModuleList([
            self._build_head(feature_dim, signal_length)
            for _ in range(num_leads)
        ])
    
    def _build_head(self, in_features, signal_length):
        return nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, signal_length)
        )
    
    def forward(self, x):
        # Backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        features = torch.flatten(x, 1)
        
        # Per-lead prediction
        outputs = []
        for head in self.lead_heads:
            outputs.append(head(features))
        
        # (B, num_leads, signal_length)
        return torch.stack(outputs, dim=1)


class SmoothL1Loss(nn.Module):
    """Smooth L1 loss (Huber loss) - robust to outliers"""
    
    def __init__(self, beta=1.0):
        super().__init__()
        self.beta = beta
    
    def forward(self, pred, target):
        return torch.nn.functional.smooth_l1_loss(pred, target, beta=self.beta)


class DTWLoss(nn.Module):
    """
    Differentiable Dynamic Time Warping Loss.
    Handles temporal misalignment in signal prediction.
    """
    
    def __init__(self, gamma=0.5):
        super().__init__()
        self.gamma = gamma
    
    def forward(self, pred, target):
        """
        Compute differentiable DTW loss.
        
        Args:
            pred: (B, L) predicted signal
            target: (B, L) target signal
        
        Returns:
            DTW loss value
        """
        # Compute pairwise distances
        B, L = pred.shape
        
        # (B, L, L)
        dist = torch.cdist(pred.unsqueeze(2), target.unsqueeze(2), p=2).squeeze(-1)
        
        # Initialize DTW matrix
        dtw = torch.zeros(B, L + 1, L + 1, device=pred.device)
        dtw[:, 0, 1:] = float('inf')
        dtw[:, 1:, 0] = float('inf')
        dtw[:, 0, 0] = 0
        
        # Fill DTW matrix
        for i in range(1, L + 1):
            for j in range(1, L + 1):
                cost = dist[:, i - 1, j - 1]
                dtw[:, i, j] = cost + torch.min(torch.stack([
                    dtw[:, i - 1, j],
                    dtw[:, i, j - 1],
                    dtw[:, i - 1, j - 1]
                ], dim=0), dim=0)[0]
        
        return dtw[:, L, L].mean()


class FrequencyDomainLoss(nn.Module):
    """Loss in frequency domain (FFT-based)"""
    
    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = weight
    
    def forward(self, pred, target):
        """
        Compute frequency domain loss using FFT.
        Ensures predicted signal has similar frequency content.
        """
        # FFT
        pred_fft = torch.fft.rfft(pred, dim=-1)
        target_fft = torch.fft.rfft(target, dim=-1)
        
        # Magnitude loss
        loss = torch.mean(torch.abs(torch.abs(pred_fft) - torch.abs(target_fft)))
        
        return self.weight * loss


class CombinedRegressionLoss(nn.Module):
    """
    Combined loss: MSE + DTW + Smoothness + Frequency
    """
    
    def __init__(self, alpha=0.5, beta=0.2, gamma=0.15, delta=0.15):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        
        self.mse_loss = nn.MSELoss()
        self.dtw_loss = DTWLoss()
        self.freq_loss = FrequencyDomainLoss()
    
    def forward(self, pred, target):
        # MSE
        mse = self.mse_loss(pred, target)
        
        # DTW
        dtw = self.dtw_loss(pred, target)
        
        # Frequency domain
        freq = self.freq_loss(pred, target)
        
        # Smoothness (regularization - predict smooth signals)
        # Penalize high-frequency changes
        diff = torch.diff(pred, dim=-1)
        smoothness = torch.mean(diff ** 2)
        
        total_loss = (
            self.alpha * mse +
            self.beta * dtw +
            self.gamma * smoothness +
            self.delta * freq
        )
        
        return total_loss


if __name__ == '__main__':
    # Test code
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing Regression Models on {device}...\n")
    
    # Test ResNetRegressor
    print("1. Testing ResNetRegressor:")
    model_reg = ResNetRegressor(signal_length=5000, pretrained=True, in_channels=1).to(device)
    print(f"   ✓ Model created: {sum(p.numel() for p in model_reg.parameters())} parameters")
    
    x = torch.randn(2, 1, 224, 224).to(device)
    y = model_reg(x)
    print(f"   ✓ Forward pass: input {x.shape} → output {y.shape}")
    
    # Test MultiLeadRegressor
    print("\n2. Testing MultiLeadRegressor:")
    model_multi = MultiLeadRegressor(signal_length=5000, num_leads=12, pretrained=True).to(device)
    print(f"   ✓ Model created: {sum(p.numel() for p in model_multi.parameters())} parameters")
    
    y_multi = model_multi(x)
    print(f"   ✓ Forward pass: input {x.shape} → output {y_multi.shape}")
    
    # Test loss functions
    print("\n3. Testing Loss Functions:")
    criterion = CombinedRegressionLoss(alpha=0.5, beta=0.2, gamma=0.2, delta=0.1)
    target = torch.randn(2, 5000).to(device)
    loss = criterion(y, target)
    print(f"   ✓ Combined loss: {loss.item():.6f}")
    
    print("\n✅ Regression models working correctly!")
