import torch
import torch.nn as nn
import torch.nn.functional as F

class HybridLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, bce_weight=0.5, smooth=1e-6):
        super(HybridLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, pred, target):
        mask = (target != -1.0).float()
        target_safe = torch.clamp(target, 0.0, 1.0) 

        pred_flat = pred.view(-1)
        target_flat = target_safe.view(-1)
        mask_flat = mask.view(-1)

        pred_m = pred_flat * mask_flat
        target_m = target_flat * mask_flat

        tp = (pred_m * target_m).sum()
        fp = (pred_m * (1.0 - target_m)).sum()
        fn = ((1.0 - pred_m) * target_m).sum()
        
        tversky_score = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        tversky_loss = 1.0 - tversky_score

        pred_bce_safe = torch.clamp(pred_flat, self.smooth, 1.0 - self.smooth)
        bce_loss_map = F.binary_cross_entropy(pred_bce_safe, target_flat, reduction='none')
        bce_loss = (bce_loss_map * mask_flat).sum() / (mask_flat.sum() + self.smooth)

        hybrid_loss = (self.bce_weight * bce_loss) + ((1.0 - self.bce_weight) * tversky_loss)
        return hybrid_loss

class RainfallForecastModel(nn.Module):
    def __init__(self):
        super(RainfallForecastModel, self).__init__()
        self.conv3d_1 = nn.Conv3d(2, 16, kernel_size=(1, 5, 5), stride=(1, 4, 4), padding=(0, 2, 2))
        self.conv3d_2 = nn.Conv3d(16, 32, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.time_mixer = nn.Conv2d(32 * 12, 128, kernel_size=3, padding=1)
        self.mhsa = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
        self.ln = nn.LayerNorm(128)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False), 
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 1, 1), nn.Sigmoid()
        )
        
    def forward(self, x):
        x = F.relu(self.conv3d_1(x)) 
        x = F.relu(self.conv3d_2(x)) 
        x = x.view(x.shape[0], 32 * 12, 32, 32)
        x = F.relu(self.time_mixer(x)) 
        B, C2, H2, W2 = x.shape
        x_flat = x.view(B, C2, H2*W2).permute(0, 2, 1) 
        attn_out, _ = self.mhsa(x_flat, x_flat, x_flat)
        x_res = self.ln(x_flat + attn_out).permute(0, 2, 1).view(B, C2, H2, W2)
        return self.up(x_res)