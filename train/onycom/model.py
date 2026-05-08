import torch
import torch.nn as nn
import torch.nn.functional as F
import onycom.config as config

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
        self.time_mixer = nn.Conv2d(32 * config.FRAMES, 128, kernel_size=3, padding=1)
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
        x = x.view(x.shape[0], 32 * config.FRAMES, 32, 32)
        x = F.relu(self.time_mixer(x)) 
        B, C2, H2, W2 = x.shape
        x_flat = x.view(B, C2, H2*W2).permute(0, 2, 1) 
        attn_out, _ = self.mhsa(x_flat, x_flat, x_flat)
        x_res = self.ln(x_flat + attn_out).permute(0, 2, 1).view(B, C2, H2, W2)
        return self.up(x_res)
    


# ==========================================
# [모델 V2] 멀티모달 (레이더 + AWS 강우량) 모델
# ==========================================
class MultimodalRainfallModel(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4):
        super().__init__()
        self.embed_dim = embed_dim
        
        # 1. 특징 추출기 (Feature Extractor)
        self.radar_extractor = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=(3, 3, 3), padding=1), nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 4, 4)),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=1), nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2))
        )
        self.radar_proj = nn.Conv2d(32 * 12, embed_dim, kernel_size=3, padding=1)
        
        # AWS 추출 (input_size=25 기준)
        self.aws_extractor = nn.LSTM(input_size=25, hidden_size=64, num_layers=2, batch_first=True)
        self.aws_proj = nn.Linear(64, embed_dim)

        # 2. 특징 인코더 (Self Attention)
        self.radar_self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.aws_self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        
        # 3. 교차-모드 특징 인코더 (Cross-Attention Layer)
        self.cross_attn_radar_to_aws = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.cross_attn_aws_to_radar = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        
        # 4. 디코더 (Decoder - 최종 예측)
        self.final_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, 256), nn.ReLU(),
            nn.Linear(256, 128)
        )
        self.upsample = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False)
        self.final_conv = nn.Conv2d(128, 1, kernel_size=3, padding=1)

    def forward(self, x_radar, x_aws):
        B = x_radar.size(0)
        
        # --- 1. 특징 추출 ---
        feat_radar = self.radar_extractor(x_radar)
        feat_radar = feat_radar.view(B, -1, feat_radar.size(-2), feat_radar.size(-1))
        feat_radar = F.relu(self.radar_proj(feat_radar))
        H, W = feat_radar.shape[2], feat_radar.shape[3]
        seq_radar = feat_radar.view(B, self.embed_dim, -1).permute(0, 2, 1)
        
        out_aws, _ = self.aws_extractor(x_aws)
        seq_aws = self.aws_proj(out_aws) 

        # --- 2. 셀프 어텐션 ---
        sa_radar, _ = self.radar_self_attn(seq_radar, seq_radar, seq_radar)
        sa_aws, _ = self.aws_self_attn(seq_aws, seq_aws, seq_aws)
        
        # --- 3. 크로스 어텐션 ---
        ca_radar, _ = self.cross_attn_radar_to_aws(query=sa_radar, key=sa_aws, value=sa_aws)
        ca_aws, _ = self.cross_attn_aws_to_radar(query=sa_aws, key=sa_radar, value=sa_radar)
        
        # --- 4. 디코더 융합 ---
        ca_aws_pooled = ca_aws.mean(dim=1, keepdim=True).expand(-1, ca_radar.size(1), -1)
        fused = torch.cat([ca_radar, ca_aws_pooled], dim=-1)
        
        out = self.final_mlp(fused)
        out = out.permute(0, 2, 1).view(B, 128, H, W)
        
        out = self.upsample(out)
        out = torch.sigmoid(self.final_conv(out))
        
        return out