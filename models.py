# -*- coding: utf-8 -*-
"""
Shared model components for MAE pretraining and CLIP training.

This module contains:
- Signal encoders: ViT (MONAI) and Hiera for 1D/2D/3D
- Text encoders: HuggingFace-based (MedCPT, BiomedBERT, etc.)
- MAE components: ViTAutoEnc, HieraAutoEnc, PatchMasking
- Utility functions: load_mae_pretrained_weights, get_model_base

Usage:
    from models import build_signal_encoder, build_mae_masking, load_mae_pretrained_weights
"""
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# MONAI 원본 (기존 방식, 안정적)
from monai.networks.nets import ViT as MonaiViT
from monai.networks.nets import ViTAutoEnc as MonaiViTAutoEnc

# 로컬 커스텀 버전은 아래에 정의됨 (CustomViT, CustomViTAutoEnc)


# ============================================================================
# Hiera: Hierarchical Vision Transformer
# ============================================================================

class WindowAttention(nn.Module):
    """Window-based multi-head self-attention for Hiera."""
    def __init__(self, dim, num_heads, window_size, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # unbind avoids aliased views (safe for DDP)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class HieraBlock(nn.Module):
    """Hiera transformer block with window attention."""
    def __init__(self, dim, num_heads, window_size, mlp_ratio=4., qkv_bias=True,
                 drop=0., attn_drop=0., drop_path=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, num_heads, window_size, qkv_bias, attn_drop, drop)
        self.drop_path = nn.Identity() if drop_path == 0. else nn.Dropout(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchMerging(nn.Module):
    """
    Adaptive patch merging layer for downsampling in Hiera.
    Only downsamples dimensions that have size >= 2.
    This handles cases like 3D volumes with small depth (e.g., 2x24x24).
    """
    def __init__(self, dim, out_dim, spatial_dims=1, adaptive=True):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.dim = dim
        self.out_dim = out_dim
        self.adaptive = adaptive
        # Will create reduction layer dynamically based on actual merge factor
        # For fixed merge: 2 ** spatial_dims
        # For adaptive: depends on which dims can be halved
        self._reduction_layers = nn.ModuleDict()
        self._norm_layers = nn.ModuleDict()

        # Pre-create common merge factors
        for merge_factor in [2, 4, 8]:
            self._reduction_layers[str(merge_factor)] = nn.Linear(dim * merge_factor, out_dim, bias=False)
            self._norm_layers[str(merge_factor)] = nn.LayerNorm(dim * merge_factor)

    def _get_layers(self, merge_factor):
        """Get or create layers for given merge factor."""
        key = str(merge_factor)
        if key not in self._reduction_layers:
            device = next(self.parameters()).device
            self._reduction_layers[key] = nn.Linear(self.dim * merge_factor, self.out_dim, bias=False).to(device)
            self._norm_layers[key] = nn.LayerNorm(self.dim * merge_factor).to(device)
        return self._norm_layers[key], self._reduction_layers[key]

    def forward(self, x, spatial_shape):
        """
        Args:
            x: (B, N, C) where N = product of spatial_shape
            spatial_shape: tuple of spatial dimensions
        Returns:
            x: (B, N', out_dim)
            new_spatial_shape: tuple of (adaptively) halved spatial dimensions
        """
        B, N, C = x.shape

        if self.spatial_dims == 1:
            L = spatial_shape[0]
            if L >= 2:
                x = x.view(B, L // 2, 2, C)
                x = x.view(B, L // 2, 2 * C)
                new_shape = (L // 2,)
                merge_factor = 2
            else:
                # Cannot downsample, just project
                new_shape = (L,)
                merge_factor = 1

        elif self.spatial_dims == 2:
            H, W = spatial_shape
            can_h = H >= 2
            can_w = W >= 2

            x = x.view(B, H, W, C)
            if can_h and can_w:
                x = x.view(B, H // 2, 2, W // 2, 2, C)
                x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H // 2, W // 2, 4 * C)
                x = x.view(B, (H // 2) * (W // 2), 4 * C)
                new_shape = (H // 2, W // 2)
                merge_factor = 4
            elif can_h:
                x = x.view(B, H // 2, 2, W, C)
                x = x.permute(0, 1, 3, 2, 4).contiguous().view(B, H // 2, W, 2 * C)
                x = x.view(B, (H // 2) * W, 2 * C)
                new_shape = (H // 2, W)
                merge_factor = 2
            elif can_w:
                x = x.view(B, H, W // 2, 2, C)
                x = x.permute(0, 1, 2, 3, 4).contiguous().view(B, H, W // 2, 2 * C)
                x = x.view(B, H * (W // 2), 2 * C)
                new_shape = (H, W // 2)
                merge_factor = 2
            else:
                x = x.view(B, H * W, C)
                new_shape = (H, W)
                merge_factor = 1

        else:  # 3D
            D, H, W = spatial_shape
            can_d = D >= 2
            can_h = H >= 2
            can_w = W >= 2

            x = x.view(B, D, H, W, C)

            if can_d and can_h and can_w:
                # Full 3D downsampling
                x = x.view(B, D // 2, 2, H // 2, 2, W // 2, 2, C)
                x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(B, D // 2, H // 2, W // 2, 8 * C)
                x = x.view(B, (D // 2) * (H // 2) * (W // 2), 8 * C)
                new_shape = (D // 2, H // 2, W // 2)
                merge_factor = 8
            elif can_h and can_w:
                # Only downsample H, W (depth is too small)
                x = x.view(B, D, H // 2, 2, W // 2, 2, C)
                x = x.permute(0, 1, 2, 4, 3, 5, 6).contiguous().view(B, D, H // 2, W // 2, 4 * C)
                x = x.view(B, D * (H // 2) * (W // 2), 4 * C)
                new_shape = (D, H // 2, W // 2)
                merge_factor = 4
            elif can_d and can_h:
                x = x.view(B, D // 2, 2, H // 2, 2, W, C)
                x = x.permute(0, 1, 3, 5, 2, 4, 6).contiguous().view(B, D // 2, H // 2, W, 4 * C)
                x = x.view(B, (D // 2) * (H // 2) * W, 4 * C)
                new_shape = (D // 2, H // 2, W)
                merge_factor = 4
            elif can_d and can_w:
                x = x.view(B, D // 2, 2, H, W // 2, 2, C)
                x = x.permute(0, 1, 3, 4, 2, 5, 6).contiguous().view(B, D // 2, H, W // 2, 4 * C)
                x = x.view(B, (D // 2) * H * (W // 2), 4 * C)
                new_shape = (D // 2, H, W // 2)
                merge_factor = 4
            elif can_h:
                x = x.view(B, D, H // 2, 2, W, C)
                x = x.permute(0, 1, 2, 4, 3, 5).contiguous().view(B, D, H // 2, W, 2 * C)
                x = x.view(B, D * (H // 2) * W, 2 * C)
                new_shape = (D, H // 2, W)
                merge_factor = 2
            elif can_w:
                x = x.view(B, D, H, W // 2, 2, C)
                x = x.permute(0, 1, 2, 3, 4, 5).contiguous().view(B, D, H, W // 2, 2 * C)
                x = x.view(B, D * H * (W // 2), 2 * C)
                new_shape = (D, H, W // 2)
                merge_factor = 2
            elif can_d:
                x = x.view(B, D // 2, 2, H, W, C)
                x = x.permute(0, 1, 3, 4, 2, 5).contiguous().view(B, D // 2, H, W, 2 * C)
                x = x.view(B, (D // 2) * H * W, 2 * C)
                new_shape = (D // 2, H, W)
                merge_factor = 2
            else:
                # Cannot downsample any dimension
                x = x.view(B, D * H * W, C)
                new_shape = (D, H, W)
                merge_factor = 1

        if merge_factor > 1:
            norm, reduction = self._get_layers(merge_factor)
            x = norm(x)
            x = reduction(x)
        else:
            # No merging possible, create identity-like projection if needed
            if C != self.out_dim:
                if not hasattr(self, '_identity_proj'):
                    self._identity_proj = nn.Linear(C, self.out_dim, bias=False).to(x.device)
                x = self._identity_proj(x)

        return x, new_shape


class HieraEncoder(nn.Module):
    """
    Hierarchical Vision Transformer (Hiera) Encoder.
    Supports 1D, 2D, and 3D data with multi-scale feature extraction.
    Supports anisotropic patch sizes (different patch size per dimension).

    Architecture:
    - Stage 1: High resolution, local attention
    - Stage 2: 2x downsampling, larger receptive field
    - Stage 3: 4x downsampling, global patterns
    - Stage 4: 8x downsampling, final representation

    Reference: Hiera: A Hierarchical Vision Transformer without the Bells-and-Whistles
    """
    def __init__(
        self,
        in_channels: int = 1,
        img_size: tuple = (5000,),
        patch_size = 25,  # int or tuple for anisotropic
        embed_dim: int = 96,
        depths: tuple = (2, 2, 6, 2),
        num_heads: tuple = (3, 6, 12, 24),
        window_size: int = 8,
        mlp_ratio: float = 4.,
        qkv_bias: bool = True,
        drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.1,
        num_classes: int = 512,
        spatial_dims: int = 1,
    ):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.num_stages = len(depths)
        self.embed_dim = embed_dim
        self.num_classes = num_classes

        # Normalize patch_size to tuple
        if isinstance(patch_size, (list, tuple)):
            patch_size_tuple = tuple(patch_size)
        else:
            patch_size_tuple = tuple([patch_size] * spatial_dims)
        self.patch_size = patch_size_tuple

        # Patch embedding with anisotropic support
        if spatial_dims == 1:
            self.patch_embed = nn.Conv1d(in_channels, embed_dim,
                                         kernel_size=patch_size_tuple[0],
                                         stride=patch_size_tuple[0])
            self.num_patches = img_size[0] // patch_size_tuple[0]
            self.spatial_shape = (self.num_patches,)
        elif spatial_dims == 2:
            self.patch_embed = nn.Conv2d(in_channels, embed_dim,
                                         kernel_size=patch_size_tuple,
                                         stride=patch_size_tuple)
            self.num_patches = (img_size[0] // patch_size_tuple[0]) * (img_size[1] // patch_size_tuple[1])
            self.spatial_shape = (img_size[0] // patch_size_tuple[0], img_size[1] // patch_size_tuple[1])
        else:  # 3D
            self.patch_embed = nn.Conv3d(in_channels, embed_dim,
                                         kernel_size=patch_size_tuple,
                                         stride=patch_size_tuple)
            self.num_patches = (img_size[0] // patch_size_tuple[0]) * (img_size[1] // patch_size_tuple[1]) * (img_size[2] // patch_size_tuple[2])
            self.spatial_shape = (img_size[0] // patch_size_tuple[0], img_size[1] // patch_size_tuple[1], img_size[2] // patch_size_tuple[2])

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # Build stages
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        dim = embed_dim
        for i_stage in range(self.num_stages):
            # Transformer blocks for this stage
            stage = nn.ModuleList([
                HieraBlock(
                    dim=dim,
                    num_heads=num_heads[i_stage],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:i_stage]) + j],
                )
                for j in range(depths[i_stage])
            ])
            self.stages.append(stage)

            # Downsample (except for last stage)
            if i_stage < self.num_stages - 1:
                next_dim = dim * 2
                self.downsamples.append(PatchMerging(dim, next_dim, spatial_dims))
                dim = next_dim
            else:
                self.downsamples.append(None)

        self.final_dim = dim
        self.norm = nn.LayerNorm(dim)

        # Classification head
        self.head = nn.Linear(dim, num_classes)

        # Multi-layer feature fusion (Option 1: Weighted Sum)
        # Each stage has different dimensions: embed_dim, 2*embed_dim, 4*embed_dim, 8*embed_dim
        self.stage_dims = [embed_dim * (2 ** i) for i in range(self.num_stages)]

        # Project each stage to same dimension for fusion
        self.stage_projs = nn.ModuleList([
            nn.Linear(stage_dim, num_classes) for stage_dim in self.stage_dims
        ])

        # Learnable weights for combining stages (initialized equally)
        self.stage_weights = nn.Parameter(torch.ones(self.num_stages) / self.num_stages)

        # Whether to use multi-layer fusion (can be toggled)
        self.use_multi_layer = False

        # Initialize weights
        nn.init.trunc_normal_(self.pos_embed, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        """Extract hierarchical features."""
        # Patch embedding
        x = self.patch_embed(x)
        if self.spatial_dims == 1:
            x = x.transpose(1, 2)  # (B, C, L) -> (B, L, C)
        elif self.spatial_dims == 2:
            B, C, H, W = x.shape
            x = x.flatten(2).transpose(1, 2)  # (B, C, H, W) -> (B, H*W, C)
        else:  # 3D
            B, C, D, H, W = x.shape
            x = x.flatten(2).transpose(1, 2)  # (B, C, D, H, W) -> (B, D*H*W, C)

        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Track spatial shape for downsampling
        spatial_shape = self.spatial_shape

        # Process through stages
        hidden_states = []
        for i_stage, (stage, downsample) in enumerate(zip(self.stages, self.downsamples)):
            for block in stage:
                x = block(x)
            hidden_states.append(x)

            if downsample is not None:
                x, spatial_shape = downsample(x, spatial_shape)

        x = self.norm(x)
        return x, hidden_states

    def forward(self, x):
        """
        Args:
            x: Input tensor (B, C, *spatial_dims)
        Returns:
            cls_output: (B, num_classes)
            hidden_states: List of hidden states from each stage
        """
        x, hidden_states = self.forward_features(x)

        if self.use_multi_layer:
            # Multi-layer feature fusion with learnable weights
            weights = F.softmax(self.stage_weights, dim=0)

            # Pool and project each stage, then weighted sum
            fused = None
            for i, (h, proj, w) in enumerate(zip(hidden_states, self.stage_projs, weights)):
                pooled = h.mean(dim=1)  # Global average pooling: (B, N, C) -> (B, C)
                projected = proj(pooled)  # Project to num_classes dim
                if fused is None:
                    fused = w * projected
                else:
                    fused = fused + w * projected

            cls_output = fused
        else:
            # Default: use only final stage (original behavior)
            x = x.mean(dim=1)
            cls_output = self.head(x)

        return cls_output, hidden_states


class HieraAutoEnc(nn.Module):
    """
    Hiera-based Autoencoder for MAE pretraining.
    Encoder: HieraEncoder (hierarchical)
    Decoder: Simple transformer decoder for reconstruction
    Supports anisotropic patch sizes.
    """
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        img_size: tuple = (5000,),
        patch_size = 25,  # int or tuple for anisotropic
        embed_dim: int = 96,
        depths: tuple = (2, 2, 6, 2),
        num_heads: tuple = (3, 6, 12, 24),
        window_size: int = 8,
        mlp_ratio: float = 4.,
        decoder_embed_dim: int = 256,
        decoder_depth: int = 4,
        decoder_num_heads: int = 8,
        spatial_dims: int = 1,
    ):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Normalize patch_size to tuple
        if isinstance(patch_size, (list, tuple)):
            patch_size_tuple = tuple(patch_size)
        else:
            patch_size_tuple = tuple([patch_size] * spatial_dims)
        self.patch_size = patch_size_tuple

        # Calculate patch dimensions with anisotropic support
        if spatial_dims == 1:
            self.num_patches = img_size[0] // patch_size_tuple[0]
            self.patch_dim = patch_size_tuple[0] * in_channels
            self.patch_shape = (patch_size_tuple[0],)
        elif spatial_dims == 2:
            self.num_patches = (img_size[0] // patch_size_tuple[0]) * (img_size[1] // patch_size_tuple[1])
            self.patch_dim = patch_size_tuple[0] * patch_size_tuple[1] * in_channels
            self.patch_shape = patch_size_tuple
        else:  # 3D
            self.num_patches = (img_size[0] // patch_size_tuple[0]) * (img_size[1] // patch_size_tuple[1]) * (img_size[2] // patch_size_tuple[2])
            self.patch_dim = patch_size_tuple[0] * patch_size_tuple[1] * patch_size_tuple[2] * in_channels
            self.patch_shape = patch_size_tuple

        # Encoder (Hiera)
        self.encoder = HieraEncoder(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size_tuple,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            num_classes=decoder_embed_dim,  # Project to decoder dim
            spatial_dims=spatial_dims,
        )

        # Decoder
        self.decoder_embed = nn.Linear(self.encoder.final_dim, decoder_embed_dim)
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, decoder_embed_dim))

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_embed_dim,
            nhead=decoder_num_heads,
            dim_feedforward=int(decoder_embed_dim * mlp_ratio),
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=decoder_depth)
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)

        # Reconstruction head
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_dim // in_channels * out_channels)

        # Store img_size for unpatchify
        self.img_size = img_size

        nn.init.trunc_normal_(self.decoder_pos_embed, std=.02)

    def unpatchify(self, x):
        """Convert patches back to image. Supports anisotropic patch sizes."""
        ps = self.patch_size  # tuple
        if self.spatial_dims == 1:
            L = self.img_size[0]
            x = x.reshape(x.shape[0], L // ps[0], ps[0] * self.out_channels)
            x = x.reshape(x.shape[0], self.out_channels, L)
        elif self.spatial_dims == 2:
            H, W = self.img_size
            pH, pW = ps
            x = x.reshape(x.shape[0], H // pH, W // pW, pH, pW, self.out_channels)
            x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
            x = x.reshape(x.shape[0], self.out_channels, H, W)
        else:  # 3D
            D, H, W = self.img_size
            pD, pH, pW = ps
            x = x.reshape(x.shape[0], D // pD, H // pH, W // pW, pD, pH, pW, self.out_channels)
            x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
            x = x.reshape(x.shape[0], self.out_channels, D, H, W)
        return x

    def forward(self, x):
        """
        Args:
            x: Input tensor (B, C, *spatial_dims)
        Returns:
            recon: Reconstructed signal (B, C, *spatial_dims)
            hidden_states: List of encoder hidden states
        """
        # Encode
        _, hidden_states = self.encoder.forward_features(x)

        # Get final encoder output (before head)
        encoder_out = hidden_states[-1]

        # Upsample encoder output to match num_patches if needed
        B, N, C = encoder_out.shape
        if N != self.num_patches:
            # Simple upsampling via interpolation
            encoder_out = encoder_out.transpose(1, 2)  # (B, C, N)
            encoder_out = F.interpolate(encoder_out, size=self.num_patches, mode='linear', align_corners=False)
            encoder_out = encoder_out.transpose(1, 2)  # (B, num_patches, C)

        # Decode
        x = self.decoder_embed(encoder_out)
        x = x + self.decoder_pos_embed
        x = self.decoder(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)

        # Unpatchify
        recon = self.unpatchify(x)
        return recon, hidden_states


# ============================================================================
# MAE Patch-wise Masking (1D/2D/3D compatible)
# ============================================================================

class PatchMasking:
    """
    MAE-style patch-wise masking.
    Randomly selects patches and masks them with zeros.
    Aligned to patch boundaries (like original MAE paper).

    Supports anisotropic patch sizes (different patch size per dimension).
    """
    def __init__(self, input_size, patch_size, mask_ratio=0.75, dim=1):
        self.input_size = input_size
        self.mask_ratio = mask_ratio
        self.dim = dim

        # Normalize patch_size to tuple
        if isinstance(patch_size, (list, tuple)):
            self.patch_size = tuple(patch_size)
        else:
            self.patch_size = tuple([patch_size] * dim)

        # Calculate patches per dimension
        self.num_patches_per_dim = [
            input_size[i] // self.patch_size[i] for i in range(dim)
        ]

        self.total_patches = 1
        for n in self.num_patches_per_dim:
            self.total_patches *= n

        self.num_masked = int(self.total_patches * mask_ratio)

    def __call__(self, x):
        x_masked = x.clone()
        mask_indices = torch.randperm(self.total_patches)[:self.num_masked]

        for idx in mask_indices:
            if self.dim == 1:
                patch_start = idx * self.patch_size[0]
                patch_end = patch_start + self.patch_size[0]
                x_masked[:, patch_start:patch_end] = 0.0
            elif self.dim == 2:
                h_idx = idx // self.num_patches_per_dim[1]
                w_idx = idx % self.num_patches_per_dim[1]
                h_start = h_idx * self.patch_size[0]
                w_start = w_idx * self.patch_size[1]
                x_masked[:, h_start:h_start+self.patch_size[0],
                            w_start:w_start+self.patch_size[1]] = 0.0
            else:  # 3D
                d_idx = idx // (self.num_patches_per_dim[1] * self.num_patches_per_dim[2])
                remainder = idx % (self.num_patches_per_dim[1] * self.num_patches_per_dim[2])
                h_idx = remainder // self.num_patches_per_dim[2]
                w_idx = remainder % self.num_patches_per_dim[2]
                d_start = d_idx * self.patch_size[0]
                h_start = h_idx * self.patch_size[1]
                w_start = w_idx * self.patch_size[2]
                x_masked[:, d_start:d_start+self.patch_size[0],
                            h_start:h_start+self.patch_size[1],
                            w_start:w_start+self.patch_size[2]] = 0.0

        return x_masked


def build_mae_masking(input_size, patch_size, mask_ratio=0.75, dim=1):
    """Build MAE-style patch masking function.

    Args:
        input_size: tuple of input dimensions
        patch_size: int or tuple of patch sizes (anisotropic supported)
        mask_ratio: fraction of patches to mask
        dim: spatial dimensions (1, 2, or 3)
    """
    return PatchMasking(input_size, patch_size, mask_ratio, dim)


# ============================================================================
# Signal Encoder Builder
# ============================================================================

def build_signal_encoder(cfg, for_mae=False):
    """
    Build signal encoder based on data_mode and encoder_type.

    Args:
        cfg: Config object with model settings
        for_mae: If True, build autoencoder for MAE pretraining
                 If False, build encoder for CLIP training

    Returns:
        encoder: nn.Module
        dim: spatial dimensions (1, 2, or 3)
    """
    data_mode = cfg.data_mode
    encoder_type = getattr(cfg, 'encoder_type', 'vit')

    # Helper to get patch_size as tuple
    def get_patch_size_tuple(spatial_dims):
        ps = cfg.monai_patch_size
        if isinstance(ps, (list, tuple)):
            if len(ps) == spatial_dims:
                return tuple(ps)
            elif len(ps) == 1:
                return tuple(ps * spatial_dims)
            else:
                raise ValueError(f"patch_size {ps} doesn't match spatial_dims={spatial_dims}")
        else:
            return tuple([ps] * spatial_dims)

    # Determine spatial dimensions and sizes
    if data_mode == '1d':
        dim = 1
        img_size = (cfg.signal_length,)
    elif data_mode == '2d':
        dim = 2
        img_size = tuple(cfg.input_size) if len(cfg.input_size) >= 2 else (cfg.input_size[0], cfg.input_size[0])
    elif data_mode == '3d':
        dim = 3
        img_size = tuple(cfg.input_size)
    else:
        raise ValueError(f"Unknown data_mode: {data_mode}")

    patch_size_tuple = get_patch_size_tuple(dim)

    print(f"Building encoder: type={encoder_type}, mode={data_mode}, for_mae={for_mae}")
    print(f"  img_size={img_size}, patch_size={patch_size_tuple}")

    if encoder_type == 'vit':
        # MONAI 원본 ViT (안정적, 기본값)
        if for_mae:
            encoder = MonaiViTAutoEnc(
                in_channels=cfg.model_input_channels,
                out_channels=cfg.model_input_channels,
                img_size=img_size,
                patch_size=patch_size_tuple,
                spatial_dims=dim,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
            )
        else:
            encoder = MonaiViT(
                in_channels=cfg.model_input_channels,
                img_size=img_size,
                patch_size=patch_size_tuple,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
                spatial_dims=dim,
                classification=True,
                num_classes=cfg.embed_dim,
            )

    elif encoder_type == 'custom_vit':
        # Custom ViT (실험용: RoPE 등)
        use_rope = getattr(cfg, 'use_rope', False)
        if for_mae:
            encoder = CustomViTAutoEnc(
                in_channels=cfg.model_input_channels,
                out_channels=cfg.model_input_channels,
                img_size=img_size,
                patch_size=patch_size_tuple,
                spatial_dims=dim,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
                qkv_bias=True,
                use_rope=use_rope,
            )
        else:
            encoder = CustomViT(
                in_channels=cfg.model_input_channels,
                img_size=img_size,
                patch_size=patch_size_tuple,
                hidden_size=cfg.monai_embed_dim,
                mlp_dim=cfg.monai_mlp_dim,
                num_layers=cfg.monai_num_layers,
                num_heads=cfg.monai_num_heads,
                spatial_dims=dim,
                num_classes=cfg.embed_dim,
                qkv_bias=True,
                use_rope=use_rope,
            )

    elif encoder_type == 'hiera':
        # Hiera settings from config or defaults
        hiera_embed_dim = getattr(cfg, 'hiera_embed_dim', 96)
        hiera_depths = getattr(cfg, 'hiera_depths', (2, 2, 6, 2))
        hiera_num_heads = getattr(cfg, 'hiera_num_heads', (3, 6, 12, 24))
        hiera_window_size = getattr(cfg, 'hiera_window_size', 8)

        if for_mae:
            encoder = HieraAutoEnc(
                in_channels=cfg.model_input_channels,
                out_channels=cfg.model_input_channels,
                img_size=img_size,
                patch_size=patch_size_tuple,
                embed_dim=hiera_embed_dim,
                depths=hiera_depths,
                num_heads=hiera_num_heads,
                window_size=hiera_window_size,
                decoder_embed_dim=getattr(cfg, 'hiera_decoder_dim', 256),
                decoder_depth=getattr(cfg, 'hiera_decoder_depth', 4),
                decoder_num_heads=getattr(cfg, 'hiera_decoder_heads', 8),
                spatial_dims=dim,
            )
        else:
            encoder = HieraEncoder(
                in_channels=cfg.model_input_channels,
                img_size=img_size,
                patch_size=patch_size_tuple,
                embed_dim=hiera_embed_dim,
                depths=hiera_depths,
                num_heads=hiera_num_heads,
                window_size=hiera_window_size,
                num_classes=cfg.embed_dim,
                spatial_dims=dim,
            )
    else:
        raise ValueError(f"Unknown encoder_type: {encoder_type}. Supported: 'vit', 'custom_vit', 'hiera'")

    return encoder, dim


# ============================================================================
# MAE Pretrained Weights Loading
# ============================================================================

def load_mae_pretrained_weights(signal_encoder, cfg, verbose=True):
    """
    Load MAE pretrained weights for signal encoder.

    Args:
        signal_encoder: MONAI ViT or Hiera encoder
        cfg: Config object with output_dir and monai_patch_size
        verbose: Print loading info

    Returns:
        bool: True if weights loaded successfully
    """
    if not cfg.use_pretrained_signal_encoder:
        if verbose:
            print("  MAE pretrained weights: DISABLED (training from scratch)")
        return False

    mae_paths = [
        os.path.join(cfg.output_dir, 'mae_encoder.pt'),
        os.path.join(cfg.output_dir, 'mae_best.pt'),
    ]

    mae_weights_path = None
    for path in mae_paths:
        if os.path.exists(path):
            mae_weights_path = path
            break

    if mae_weights_path is None:
        if verbose:
            print(f"  MAE pretrained weights: NOT FOUND (training from scratch)")
            print(f"    Searched paths: {mae_paths}")
        return False

    if verbose:
        print(f"  Loading MAE pretrained weights from: {mae_weights_path}")

    mae_checkpoint = torch.load(mae_weights_path, map_location='cpu', weights_only=False)

    # Handle different checkpoint formats:
    # 1. New format: {'state_dict': ..., 'config': {...}}
    # 2. mae_best.pt format: {'model_state_dict': ..., 'config': {...}}
    # 3. Legacy format: state_dict directly (no config)
    if isinstance(mae_checkpoint, dict) and ('model_state_dict' in mae_checkpoint or 'state_dict' in mae_checkpoint or 'config' in mae_checkpoint):
        # Format 1 or 2: dict with known keys
        if 'model_state_dict' in mae_checkpoint:
            mae_state = mae_checkpoint['model_state_dict']
        elif 'state_dict' in mae_checkpoint:
            mae_state = mae_checkpoint['state_dict']
        else:
            mae_state = mae_checkpoint
        mae_config = mae_checkpoint.get('config', {})
    else:
        # Format 3: Legacy format (state_dict directly, no wrapper)
        mae_state = mae_checkpoint
        mae_config = {}
        if verbose:
            print(f"  Note: Legacy format detected (no config info). Using current config settings.")

    # Check encoder_type compatibility (only if config info is available)
    current_encoder_type = getattr(cfg, 'encoder_type', 'vit')
    if mae_config:  # Only check if we have config info
        mae_encoder_type = mae_config.get('encoder_type', current_encoder_type)
        if mae_encoder_type != current_encoder_type:
            if verbose:
                print(f"  WARNING: encoder_type mismatch: MAE={mae_encoder_type}, current={current_encoder_type}")
                print(f"  Attempting to load anyway...")
        elif verbose:
            print(f"  Encoder type: {mae_encoder_type}")

    # Check patch_size compatibility
    mae_patch_size = mae_config.get('patch_size')
    if mae_patch_size:
        # Normalize both to scalar for comparison
        if isinstance(mae_patch_size, (tuple, list)):
            mae_patch_size = mae_patch_size[0]

        clip_patch_size = cfg.monai_patch_size
        if isinstance(clip_patch_size, (tuple, list)):
            clip_patch_size = clip_patch_size[0]

        if mae_patch_size != clip_patch_size:
            raise ValueError(f"Patch size mismatch: MAE={mae_patch_size}, CLIP={clip_patch_size}")

    # Filter out decoder layers and projection layers (they have different dims for MAE vs CLIP)
    vit_state = {}
    skipped_keys = []

    # Projection layers to skip (MAE uses hiera_decoder_dim, CLIP uses embed_dim)
    projection_prefixes = ['head.', 'stage_projs.']

    for key, value in mae_state.items():
        # Skip decoder layers
        if any(key.startswith(prefix) for prefix in ['decoder', 'deconv', 'out_', 'decoder_']):
            skipped_keys.append(key)
            continue

        # Skip projection layers (dimension mismatch between MAE and CLIP)
        if any(key.startswith(prefix) for prefix in projection_prefixes):
            skipped_keys.append(key)
            continue

        # For HieraAutoEnc, extract encoder weights
        if key.startswith('encoder.'):
            new_key = key[8:]  # Remove 'encoder.' prefix
            vit_state[new_key] = value
        else:
            vit_state[key] = value

    missing, unexpected = signal_encoder.load_state_dict(vit_state, strict=False)

    if verbose:
        print(f"  MAE weights loaded: {len(vit_state)} keys")
        if missing:
            # Filter out expected missing keys (projection layers will be trained from scratch)
            missing_important = [k for k in missing
                                 if 'classification' not in k
                                 and 'head' not in k
                                 and 'stage_projs' not in k]
            if missing_important:
                print(f"  Missing: {missing_important[:5]}..." if len(missing_important) > 5 else f"  Missing: {missing_important}")
        if skipped_keys:
            # Count decoder vs projection keys
            decoder_skipped = [k for k in skipped_keys if any(k.startswith(p) for p in ['decoder', 'deconv', 'out_', 'decoder_'])]
            proj_skipped = [k for k in skipped_keys if any(k.startswith(p) for p in ['head.', 'stage_projs.'])]
            if decoder_skipped:
                print(f"  Skipped decoder keys: {len(decoder_skipped)}")
            if proj_skipped:
                print(f"  Skipped projection keys (will be trained for embed_dim={getattr(cfg, 'embed_dim', 512)}): {len(proj_skipped)}")

    return True


# ============================================================================
# Utility Functions
# ============================================================================

def get_model_base(model):
    """Get base model from DDP wrapper."""
    if hasattr(model, 'module'):
        return model.module
    return model


# ============================================================================
# Custom ViT Components (for experiments: RoPE, etc.)
# Based on MONAI ViT, modified for custom positional embeddings
# ============================================================================

from collections.abc import Sequence
from monai.networks.blocks.mlp import MLPBlock
from monai.networks.layers import Conv, trunc_normal_
from monai.utils import ensure_tuple_rep


# ============================================================================
# RoPE (Rotary Position Embedding) Implementation
# ============================================================================

class RotaryPositionEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) for Vision Transformers.

    RoPE encodes position information by rotating query and key vectors,
    enabling better generalization to different sequence lengths.

    Reference: RoFormer (Su et al., 2021)
    """
    def __init__(
        self,
        dim: int,
        max_seq_len: int = 4096,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Compute inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

        # Cache for sin/cos values
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        """Build sin/cos cache for given sequence length."""
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)  # (seq_len, dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)

        self.register_buffer('cos_cached', emb.cos(), persistent=False)
        self.register_buffer('sin_cached', emb.sin(), persistent=False)

    def forward(self, seq_len: int):
        """Get cos and sin for given sequence length."""
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
            self.max_seq_len = seq_len

        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def rotate_half(x):
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """
    Apply rotary position embedding to query and key tensors.

    Args:
        q: Query tensor of shape (B, num_heads, N, head_dim)
        k: Key tensor of shape (B, num_heads, N, head_dim)
        cos: Cosine tensor of shape (N, head_dim)
        sin: Sine tensor of shape (N, head_dim)

    Returns:
        Rotated q and k tensors
    """
    # Broadcast cos/sin to match q/k shape
    # Clone to detach from buffer storage (avoids inplace-modification error in DDP
    # when model is called multiple times in the same training step)
    cos = cos.unsqueeze(0).unsqueeze(0).clone()  # (1, 1, N, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0).clone()  # (1, 1, N, head_dim)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


class CustomSelfAttention(nn.Module):
    """
    Custom Self-Attention with optional RoPE support.

    Args:
        hidden_size: Dimension of input features
        num_heads: Number of attention heads
        dropout_rate: Dropout rate
        qkv_bias: Whether to use bias in QKV projection
        use_rope: Whether to use Rotary Position Embedding
        max_seq_len: Maximum sequence length for RoPE cache
    """
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        qkv_bias: bool = True,
        use_rope: bool = False,
        max_seq_len: int = 4096,
    ) -> None:
        super().__init__()

        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size {hidden_size} must be divisible by num_heads {num_heads}")

        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_rope = use_rope

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_rate)

        if use_rope:
            self.rope = RotaryPositionEmbedding(self.head_dim, max_seq_len)

    def forward(self, x):
        B, N, C = x.shape

        # QKV projection
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv.unbind(0)  # unbind avoids aliased views (safe for DDP)

        # Apply RoPE if enabled
        if self.use_rope:
            cos, sin = self.rope(N)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        # Output projection
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)

        return x


class CustomPatchEmbeddingBlock(nn.Module):
    """
    Custom patch embedding block for ViT.
    Supports conv-based patch embedding with optional learnable position embeddings.

    Args:
        in_channels: Number of input channels
        img_size: Input image size
        patch_size: Patch size for embedding
        hidden_size: Hidden dimension
        num_heads: Number of attention heads
        dropout_rate: Dropout rate
        spatial_dims: Number of spatial dimensions (2 or 3)
        use_rope: If True, skip learnable position embeddings (RoPE applied in attention)
    """
    def __init__(
        self,
        in_channels: int,
        img_size: Sequence[int] | int,
        patch_size: Sequence[int] | int,
        hidden_size: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        spatial_dims: int = 3,
        use_rope: bool = False,
    ) -> None:
        super().__init__()

        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size {hidden_size} should be divisible by num_heads {num_heads}.")

        img_size = ensure_tuple_rep(img_size, spatial_dims)
        patch_size = ensure_tuple_rep(patch_size, spatial_dims)

        self.n_patches = np.prod([im_d // p_d for im_d, p_d in zip(img_size, patch_size)])
        self.spatial_dims = spatial_dims
        self.use_rope = use_rope

        # Conv-based patch embedding
        self.patch_embeddings = Conv[Conv.CONV, spatial_dims](
            in_channels=in_channels, out_channels=hidden_size,
            kernel_size=patch_size, stride=patch_size
        )

        # Learnable position embeddings (only if not using RoPE)
        if not use_rope:
            self.position_embeddings = nn.Parameter(torch.zeros(1, self.n_patches, hidden_size))
            trunc_normal_(self.position_embeddings, mean=0.0, std=0.02, a=-2.0, b=2.0)
        else:
            self.position_embeddings = None

        self.dropout = nn.Dropout(dropout_rate)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, mean=0.0, std=0.02, a=-2.0, b=2.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.patch_embeddings(x)
        x = x.flatten(2).transpose(-1, -2)  # (B, C, *spatial) -> (B, N, C)
        if self.position_embeddings is not None:
            x = x + self.position_embeddings
        x = self.dropout(x)
        return x


class CustomTransformerBlock(nn.Module):
    """
    Custom transformer block for ViT with optional RoPE support.

    Args:
        hidden_size: Hidden dimension
        mlp_dim: MLP hidden dimension
        num_heads: Number of attention heads
        dropout_rate: Dropout rate
        qkv_bias: Whether to use bias in QKV projection
        use_rope: Whether to use Rotary Position Embedding
        max_seq_len: Maximum sequence length for RoPE cache
    """
    def __init__(
        self,
        hidden_size: int,
        mlp_dim: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        qkv_bias: bool = True,
        use_rope: bool = False,
        max_seq_len: int = 4096,
    ) -> None:
        super().__init__()

        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size should be divisible by num_heads.")

        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = CustomSelfAttention(
            hidden_size, num_heads, dropout_rate, qkv_bias,
            use_rope=use_rope, max_seq_len=max_seq_len
        )
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = MLPBlock(hidden_size, mlp_dim, dropout_rate)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class CustomViT(nn.Module):
    """
    Custom Vision Transformer for CLIP training.
    Based on MONAI ViT, with custom components for experiments.

    Args:
        use_rope: If True, use Rotary Position Embedding instead of learnable pos embed
    """
    def __init__(
        self,
        in_channels: int,
        img_size: Sequence[int] | int,
        patch_size: Sequence[int] | int,
        hidden_size: int = 768,
        mlp_dim: int = 3072,
        num_layers: int = 12,
        num_heads: int = 12,
        num_classes: int = 512,
        dropout_rate: float = 0.0,
        spatial_dims: int = 3,
        qkv_bias: bool = True,
        use_rope: bool = False,
    ) -> None:
        super().__init__()

        img_size_tuple = ensure_tuple_rep(img_size, spatial_dims)
        patch_size_tuple = ensure_tuple_rep(patch_size, spatial_dims)
        n_patches = np.prod([im_d // p_d for im_d, p_d in zip(img_size_tuple, patch_size_tuple)])

        self.patch_embedding = CustomPatchEmbeddingBlock(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            spatial_dims=spatial_dims,
            use_rope=use_rope,
        )

        self.blocks = nn.ModuleList([
            CustomTransformerBlock(
                hidden_size, mlp_dim, num_heads, dropout_rate, qkv_bias,
                use_rope=use_rope, max_seq_len=n_patches + 64  # +64 for safety margin
            )
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(hidden_size)
        self.classification_head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.patch_embedding(x)
        hidden_states_out = []
        for blk in self.blocks:
            x = blk(x)
            hidden_states_out.append(x)
        x = self.norm(x)
        # Global average pooling
        x = x.mean(dim=1)
        x = self.classification_head(x)
        return x, hidden_states_out


class CustomViTAutoEnc(nn.Module):
    """
    Custom ViT Autoencoder for MAE pretraining.
    Based on MONAI ViTAutoEnc, with custom components for experiments.

    Args:
        use_rope: If True, use Rotary Position Embedding instead of learnable pos embed
    """
    def __init__(
        self,
        in_channels: int,
        img_size: Sequence[int] | int,
        patch_size: Sequence[int] | int,
        out_channels: int = 1,
        deconv_chns: int = 16,
        hidden_size: int = 768,
        mlp_dim: int = 3072,
        num_layers: int = 12,
        num_heads: int = 12,
        dropout_rate: float = 0.0,
        spatial_dims: int = 3,
        qkv_bias: bool = True,
        use_rope: bool = False,
    ) -> None:
        super().__init__()

        self.patch_size = ensure_tuple_rep(patch_size, spatial_dims)
        self.img_size = ensure_tuple_rep(img_size, spatial_dims)
        self.spatial_dims = spatial_dims
        n_patches = np.prod([im_d // p_d for im_d, p_d in zip(self.img_size, self.patch_size)])

        self.patch_embedding = CustomPatchEmbeddingBlock(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            spatial_dims=spatial_dims,
            use_rope=use_rope,
        )

        self.blocks = nn.ModuleList([
            CustomTransformerBlock(
                hidden_size, mlp_dim, num_heads, dropout_rate, qkv_bias,
                use_rope=use_rope, max_seq_len=n_patches + 64  # +64 for safety margin
            )
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(hidden_size)

        # Decoder: 2-stage progressive ConvTranspose upsampling
        # Factorize each patch_size dimension into two steps to avoid checkerboard artifacts
        # e.g. patch=16 → 4×4, patch=32 → 4×8, patch=25 → 5×5
        conv_trans = Conv[Conv.CONVTRANS, spatial_dims]
        up1, up2 = self._factorize_patch_size(self.patch_size)
        self.conv3d_transpose = conv_trans(
            hidden_size, deconv_chns, kernel_size=up1, stride=up1
        )
        self.conv3d_transpose_1 = conv_trans(
            deconv_chns, out_channels, kernel_size=up2, stride=up2
        )

    @staticmethod
    def _factorize_patch_size(patch_size):
        """Factorize each patch_size dim into two upsampling steps."""
        up1, up2 = [], []
        for p in patch_size:
            s = int(math.sqrt(p))
            if s * s == p:
                up1.append(s)
                up2.append(s)
            else:
                # find factor pair closest to sqrt
                best_a = 1
                for a in range(2, p):
                    if p % a == 0 and a <= p // a:
                        best_a = a
                up1.append(best_a)
                up2.append(p // best_a)
        return tuple(up1), tuple(up2)

    def forward(self, x):
        spatial_size = x.shape[2:]
        x = self.patch_embedding(x)

        hidden_states_out = []
        for blk in self.blocks:
            x = blk(x)
            hidden_states_out.append(x)

        x = self.norm(x)
        x = x.transpose(1, 2)  # (B, N, C) -> (B, C, N)

        # Reshape to spatial dimensions
        d = [s // p for s, p in zip(spatial_size, self.patch_size)]
        x = torch.reshape(x, [x.shape[0], x.shape[1], *d])

        # Decode
        x = self.conv3d_transpose(x)
        x = self.conv3d_transpose_1(x)

        return x, hidden_states_out
