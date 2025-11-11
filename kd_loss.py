"""
Knowledge Distillation Loss Module for SDSFusion
This module provides various knowledge distillation loss functions
for transferring knowledge from teacher to student models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KDLoss(nn.Module):
    """
    Standard Knowledge Distillation Loss using KL Divergence
    """
    def __init__(self, temperature=4.0):
        super(KDLoss, self).__init__()
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits, teacher_logits):
        """
        Args:
            student_logits: output from student model
            teacher_logits: output from teacher model
        """
        student_log_softmax = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_softmax = F.softmax(teacher_logits / self.temperature, dim=1)
        
        loss = self.kl_div(student_log_softmax, teacher_softmax) * (self.temperature ** 2)
        return loss


class FeatureDistillationLoss(nn.Module):
    """
    Feature-based Knowledge Distillation Loss
    Matches intermediate feature representations
    """
    def __init__(self, loss_type='mse'):
        super(FeatureDistillationLoss, self).__init__()
        self.loss_type = loss_type
        if loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'l1':
            self.criterion = nn.L1Loss()
        elif loss_type == 'smooth_l1':
            self.criterion = nn.SmoothL1Loss()
    
    def forward(self, student_features, teacher_features):
        """
        Args:
            student_features: feature maps from student model
            teacher_features: feature maps from teacher model
        """
        # Handle list of features
        if isinstance(student_features, (list, tuple)):
            loss = 0
            for s_feat, t_feat in zip(student_features, teacher_features):
                # Adapt spatial dimensions if needed
                if s_feat.shape != t_feat.shape:
                    s_feat = F.interpolate(s_feat, size=t_feat.shape[2:], mode='bilinear', align_corners=False)
                loss += self.criterion(s_feat, t_feat)
            return loss / len(student_features)
        else:
            # Adapt spatial dimensions if needed
            if student_features.shape != teacher_features.shape:
                student_features = F.interpolate(student_features, size=teacher_features.shape[2:], 
                                                 mode='bilinear', align_corners=False)
            return self.criterion(student_features, teacher_features)


class AttentionDistillationLoss(nn.Module):
    """
    Attention Transfer Loss
    Transfers attention maps from teacher to student
    """
    def __init__(self, beta=1000.0):
        super(AttentionDistillationLoss, self).__init__()
        self.beta = beta
    
    def attention_map(self, features):
        """
        Compute attention map from feature maps
        """
        # Sum across channel dimension and normalize
        attention = torch.sum(features ** 2, dim=1, keepdim=True)
        attention = F.normalize(attention.view(attention.size(0), -1), p=2, dim=1)
        attention = attention.view(attention.size(0), 1, features.size(2), features.size(3))
        return attention
    
    def forward(self, student_features, teacher_features):
        """
        Args:
            student_features: feature maps from student model
            teacher_features: feature maps from teacher model
        """
        # Handle list of features
        if isinstance(student_features, (list, tuple)):
            loss = 0
            for s_feat, t_feat in zip(student_features, teacher_features):
                if s_feat.shape != t_feat.shape:
                    s_feat = F.interpolate(s_feat, size=t_feat.shape[2:], mode='bilinear', align_corners=False)
                s_attn = self.attention_map(s_feat)
                t_attn = self.attention_map(t_feat)
                loss += F.mse_loss(s_attn, t_attn) * self.beta
            return loss / len(student_features)
        else:
            if student_features.shape != teacher_features.shape:
                student_features = F.interpolate(student_features, size=teacher_features.shape[2:], 
                                                 mode='bilinear', align_corners=False)
            s_attn = self.attention_map(student_features)
            t_attn = self.attention_map(teacher_features)
            return F.mse_loss(s_attn, t_attn) * self.beta


class StructuralDistillationLoss(nn.Module):
    """
    Structural Similarity Loss
    Preserves SSIM between teacher and student outputs
    """
    def __init__(self, window_size=11):
        super(StructuralDistillationLoss, self).__init__()
        self.window_size = window_size
    
    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor([torch.exp(-(x - window_size // 2)**2 / float(2 * sigma**2)) 
                             for x in range(window_size)])
        return gauss / gauss.sum()
    
    def create_window(self, window_size, channel=1):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window
    
    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output: output from student model
            teacher_output: output from teacher model
        """
        # Compute SSIM loss
        window = self.create_window(self.window_size, channel=student_output.size(1)).to(student_output.device)
        
        mu_s = F.conv2d(student_output, window, padding=self.window_size//2, groups=student_output.size(1))
        mu_t = F.conv2d(teacher_output, window, padding=self.window_size//2, groups=teacher_output.size(1))
        
        mu_s_sq = mu_s.pow(2)
        mu_t_sq = mu_t.pow(2)
        mu_s_t = mu_s * mu_t
        
        sigma_s_sq = F.conv2d(student_output * student_output, window, padding=self.window_size//2, 
                              groups=student_output.size(1)) - mu_s_sq
        sigma_t_sq = F.conv2d(teacher_output * teacher_output, window, padding=self.window_size//2, 
                              groups=teacher_output.size(1)) - mu_t_sq
        sigma_s_t = F.conv2d(student_output * teacher_output, window, padding=self.window_size//2, 
                             groups=student_output.size(1)) - mu_s_t
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2 * mu_s_t + C1) * (2 * sigma_s_t + C2)) / ((mu_s_sq + mu_t_sq + C1) * (sigma_s_sq + sigma_t_sq + C2))
        
        return 1 - ssim_map.mean()


class PixelWiseKDLoss(nn.Module):
    """
    Pixel-wise Knowledge Distillation Loss for Image-to-Image tasks
    Combines soft targets (temperature-scaled) and pixel-wise matching
    """
    def __init__(self, temperature=1.0, alpha=0.5):
        super(PixelWiseKDLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
    
    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output: student model output
            teacher_output: teacher model output
        """
        # Soft target loss with temperature
        if self.temperature > 1.0:
            student_soft = F.log_softmax(student_output / self.temperature, dim=1)
            teacher_soft = F.softmax(teacher_output / self.temperature, dim=1)
            kl_loss = F.kl_div(student_soft, teacher_soft, reduction='batchmean') * (self.temperature ** 2)
        else:
            kl_loss = torch.tensor(0.0, device=student_output.device)
        
        # Pixel-wise MSE loss
        mse_loss = F.mse_loss(student_output, teacher_output)
        
        # Combined loss
        total_loss = self.alpha * kl_loss + (1 - self.alpha) * mse_loss
        
        return total_loss


class CombinedKDLoss(nn.Module):
    """
    Combined Knowledge Distillation Loss
    Combines multiple KD losses with configurable weights
    """
    def __init__(self, temperature=4.0, alpha=0.5, beta=0.3, gamma=0.2, 
                 use_kd=True, use_feature=False, use_attention=False, use_structural=True):
        super(CombinedKDLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.use_kd = use_kd
        self.use_feature = use_feature
        self.use_attention = use_attention
        self.use_structural = use_structural
        
        if self.use_feature:
            self.feature_loss = FeatureDistillationLoss()
        
        if self.use_attention:
            self.attention_loss = AttentionDistillationLoss()
        
        if self.use_structural:
            self.structural_loss = StructuralDistillationLoss()
        
        self.pixelwise_loss = PixelWiseKDLoss(temperature=temperature, alpha=alpha)
    
    def forward(self, student_output, teacher_output, student_features=None, teacher_features=None):
        """
        Args:
            student_output: student model output
            teacher_output: teacher model output
            student_features: intermediate features from student (optional)
            teacher_features: intermediate features from teacher (optional)
        """
        losses = {}
        total_loss = 0
        
        # Pixel-wise KD loss
        if self.use_kd:
            kd_loss = self.pixelwise_loss(student_output, teacher_output)
            losses['kd_loss'] = kd_loss.item() if hasattr(kd_loss, 'item') else kd_loss
            total_loss += kd_loss
        
        # Feature distillation loss
        if self.use_feature and student_features is not None and teacher_features is not None:
            feat_loss = self.feature_loss(student_features, teacher_features)
            losses['feature_loss'] = feat_loss.item() if hasattr(feat_loss, 'item') else feat_loss
            total_loss += self.beta * feat_loss
        
        # Attention distillation loss
        if self.use_attention and student_features is not None and teacher_features is not None:
            attn_loss = self.attention_loss(student_features, teacher_features)
            losses['attention_loss'] = attn_loss.item() if hasattr(attn_loss, 'item') else attn_loss
            total_loss += self.gamma * attn_loss
        
        # Structural similarity loss
        if self.use_structural:
            struct_loss = self.structural_loss(student_output, teacher_output)
            losses['structural_loss'] = struct_loss.item() if hasattr(struct_loss, 'item') else struct_loss
            total_loss += struct_loss
        
        return total_loss, losses

