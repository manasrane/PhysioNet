"""
U-Net Segmentation Model for ECG Trace Extraction
Used for semantic segmentation of ECG traces from background.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Double convolution block (Conv -> BN -> ReLU -> Conv -> BN -> ReLU)"""
    
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downsampling block (MaxPool -> DoubleConv)"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsampling block (Upsample -> DoubleConv)"""
    
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # After concatenation, we'll have in_channels + in_channels//2 channels
            self.conv = DoubleConv(in_channels + in_channels // 2, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # Handle size differences
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net architecture for ECG trace segmentation.
    Input: (B, 1, H, W) grayscale ECG image
    Output: (B, 1, H, W) binary segmentation mask
    """
    
    def __init__(self, in_channels=1, out_channels=1, bilinear=True, features=64):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.features = features
        
        # Encoder
        self.inc = DoubleConv(in_channels, features)
        self.down1 = Down(features, features * 2)
        self.down2 = Down(features * 2, features * 4)
        self.down3 = Down(features * 4, features * 8)
        self.down4 = Down(features * 8, features * 16)
        
        # Decoder
        self.up1 = Up(features * 16, features * 8, bilinear)
        self.up2 = Up(features * 8, features * 4, bilinear)
        self.up3 = Up(features * 4, features * 2, bilinear)
        self.up4 = Up(features * 2, features, bilinear)
        
        self.outc = nn.Conv2d(features, out_channels, kernel_size=1)
    
    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        logits = self.outc(x)
        return logits


class DiceLoss(nn.Module):
    """Dice loss for segmentation"""
    
    def __init__(self, smooth=1.0, weight=None):
        super().__init__()
        self.smooth = smooth
        self.weight = weight
    
    def forward(self, pred, target):
        # pred: (B, C, H, W)
        # target: (B, C, H, W) or (B, H, W)
        
        if target.dim() == 3:
            target = target.unsqueeze(1)
        
        pred = torch.sigmoid(pred)
        
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - dice.mean()


class CombinedSegmentationLoss(nn.Module):
    """
    Combined BCE + Dice loss for robust segmentation
    """
    
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()
    
    def forward(self, pred, target):
        if target.dim() == 3:
            target = target.unsqueeze(1).float()
        
        bce = self.bce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        
        return self.bce_weight * bce + self.dice_weight * dice


if __name__ == '__main__':
    # Test code
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing UNet on {device}...")
    
    # Create model
    model = UNet(in_channels=1, out_channels=1).to(device)
    print(f"✓ UNet model created: {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test forward pass
    x = torch.randn(2, 1, 256, 256).to(device)
    y = model(x)
    print(f"✓ Forward pass: input {x.shape} → output {y.shape}")
    
    # Test loss function
    criterion = CombinedSegmentationLoss(bce_weight=0.5, dice_weight=0.5)
    target = torch.randint(0, 2, (2, 256, 256)).float().to(device)
    loss = criterion(y, target)
    print(f"✓ Loss computed: {loss.item():.6f}")
    
    print("\n✅ Segmentation model working correctly!")
