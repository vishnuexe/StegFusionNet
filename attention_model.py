"""
Attention Model Module

Implements patch-feature attention mechanism based on:
Scaled dot-product attention across patches and features
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


class PatchFeatureAttention(nn.Module):
    """
    Cross-patch-feature attention mechanism.

    Each patch has multiple features. This attention mechanism allows
    patches and features to attend to each other, producing weighted
    representations for classification.
    """

    def __init__(
        self,
        num_patches: int,
        feature_dim: int,
        embedding_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1
    ):
        """
        Initialize attention mechanism.

        Args:
            num_patches: Number of patches (e.g., 64)
            feature_dim: Feature dimension per patch (e.g., 36)
            embedding_dim: Embedding dimension for Q, K, V projections
            num_heads: Number of attention heads
            num_layers: Number of attention layers
            dropout: Dropout rate
        """
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )

        self.num_patches = num_patches
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers

        # Total features: num_patches × feature_dim
        self.total_features = num_patches * feature_dim

        # Project input features to embedding dimension
        self.input_proj = nn.Linear(feature_dim, embedding_dim)

        # Multi-head self-attention — num_heads is now actually applied
        self.mha = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Output projection
        self.output_proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, patch_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply attention mechanism.

        Args:
            patch_features: Tensor of shape (batch_size, num_patches, feature_dim)

        Returns:
            attended: Tensor of shape (batch_size, num_patches * embedding_dim)
            attention_weights: Tensor of shape (batch_size, num_patches, num_patches)
        """
        batch_size, num_patches, feature_dim = patch_features.shape

        # Project to embedding dimension
        x = self.input_proj(patch_features)  # (batch_size, num_patches, embedding_dim)

        # Multi-head self-attention
        # attended:          (batch_size, num_patches, embedding_dim)
        # attention_weights: (batch_size, num_patches, num_patches) — averaged over heads
        attended, attention_weights = self.mha(x, x, x)

        # Apply output projection
        attended = self.output_proj(attended)

        # Flatten for FFN input
        # Shape: (batch_size, num_patches * embedding_dim)
        attended_flat = attended.reshape(batch_size, -1)

        return attended_flat, attention_weights



class PatchAttentionModel(nn.Module):
    """
    Complete attention model for patch-based steganalysis.

    Converts patch features → attention → weighted representation
    """

    def __init__(
        self,
        num_patches: int,
        feature_dim: int,
        embedding_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
        num_mixed_features: int = 0,
        num_mixed_features_2d: int = 0,
        num_raw_maps: int = 11,
        pool_size: int = 4,
        raw_patch_dim: int = 0,
        mixer_version: str = '2.0',
        mixer_pool_size: int = 4,
        extra_feature_dim: int = 0,
    ):
        """
        Initialize patch attention model.

        Args:
            num_patches: Number of patches
            feature_dim: Base handcrafted feature dimension (N, e.g. 176)
            embedding_dim: Attention embedding dimension
            num_heads: Number of attention heads (must divide embedding_dim evenly)
            num_layers: Number of attention layers
            dropout: Dropout rate
            num_mixed_features: (mixed_features1.0) M scalar linear combinations to
                append to the N features. Input to attention becomes N+M.
            num_mixed_features_2d: (mixed_features2.0/3.0) M 2D conv combinations.
                Requires the precomputed tensor to carry raw pooled maps after the
                first feature_dim elements. Input to attention becomes N + M*pool_size^2.
            num_raw_maps: Number of raw 2D feature maps (K, e.g. 11 for grayscale).
            pool_size: Output spatial pooling grid size (P, e.g. 4 for 4×4).
            raw_patch_dim: If > 0, the last raw_patch_dim values of the precomputed
                tensor are raw flattened patch pixels, appended as-is to the attention
                input (e.g. 1×32×32 = 1024 for grayscale).
            mixer_version: '2.0' = 1×1 conv at pool_size resolution (original).
                           '3.0' = 3×3 conv at mixer_pool_size resolution, then
                                   pool back to pool_size (high-res mixer).
            mixer_pool_size: Resolution at which maps are fed to the mixer for
                version '3.0' (e.g. 8 for 8×8). Must match precomputed maps.
        """
        super().__init__()

        self.num_patches = num_patches
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.num_raw_maps = num_raw_maps
        self.pool_size = pool_size
        self.raw_patch_dim = raw_patch_dim
        self.mixer_version = mixer_version
        self.mixer_pool_size = mixer_pool_size
        self.extra_feature_dim = extra_feature_dim

        # ── mixed_features1.0: scalar linear combinations ──────────────────────
        if num_mixed_features > 0:
            self.feature_mixer = nn.Linear(feature_dim, num_mixed_features, bias=False)
        else:
            self.feature_mixer = None

        # ── mixed_features2.0: 1×1 Conv2d at pool_size resolution ─────────────
        # Precomputed tensor shape: (B, P, N + K*pool_size^2)
        # ── mixed_features3.0: 3×3 Conv2d at mixer_pool_size, pool back ────────
        # Precomputed tensor shape: (B, P, N + K*mixer_pool_size^2)
        # Both produce M*pool_size^2 extra dims → attention: (B, P, N + M*pool_size^2)
        if num_mixed_features_2d > 0:
            if mixer_version == '3.0':
                self.feature_mixer_2d = nn.Conv2d(
                    num_raw_maps, num_mixed_features_2d,
                    kernel_size=3, padding=1, bias=False
                )
            else:  # '2.0'
                self.feature_mixer_2d = nn.Conv2d(
                    num_raw_maps, num_mixed_features_2d, kernel_size=1, bias=False
                )
            extra_2d = num_mixed_features_2d * pool_size * pool_size
        else:
            self.feature_mixer_2d = None
            extra_2d = 0

        attn_input_dim = (
            feature_dim
            + (num_mixed_features if num_mixed_features > 0 else 0)
            + extra_2d
            + raw_patch_dim
            + extra_feature_dim
        )

        # Stacked attention layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = attn_input_dim if i == 0 else embedding_dim
            self.layers.append(PatchFeatureAttention(
                num_patches=num_patches,
                feature_dim=in_dim,
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                dropout=dropout
            ))

        # Layer norms between attention layers
        if num_layers > 1:
            self.norms = nn.ModuleList([
                nn.LayerNorm(embedding_dim) for _ in range(num_layers - 1)
            ])
        else:
            self.norms = nn.ModuleList()

        # Output dimension after attention
        self.output_dim = num_patches * embedding_dim

    def forward(self, patch_features: torch.Tensor,
                extra: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through attention model.

        Args:
            patch_features: Tensor of shape (batch_size, num_patches, feature_dim)
            extra: optional (batch_size, num_patches, extra_feature_dim) tensor
                produced by a parallel branch (e.g. learnable SRM), concatenated
                to the per-patch features just before the attention layers.

        Returns:
            attended: Tensor of shape (batch_size, num_patches * embedding_dim)
            attention_weights: Tensor of shape (batch_size, num_patches, num_patches)
        """
        # Peel off appended raw patch pixels (always at the very end)
        if self.raw_patch_dim > 0:
            raw_pixels = patch_features[..., -self.raw_patch_dim:]        # (B, P, raw_patch_dim)
            core_feats  = patch_features[..., :-self.raw_patch_dim]       # (B, P, rest)
        else:
            raw_pixels = None
            core_feats  = patch_features

        # ── mixed_features2.0: 1×1 conv at pool_size resolution ────────────────
        # core_feats layout: [scalar(N) | flat_maps(K*pool_size^2)]
        # ── mixed_features3.0: 3×3 conv at mixer_pool_size, pooled back ────────
        # core_feats layout: [scalar(N) | flat_maps(K*mixer_pool_size^2)]
        if self.feature_mixer_2d is not None:
            scalar_feats  = core_feats[..., :self.feature_dim]            # (B, P, N)
            raw_maps_flat = core_feats[..., self.feature_dim:]            # (B, P, K*res^2)
            B, P, _ = scalar_feats.shape
            if self.mixer_version == '3.0':
                in_res = self.mixer_pool_size
            else:
                in_res = self.pool_size
            raw_maps  = raw_maps_flat.reshape(
                B * P, self.num_raw_maps, in_res, in_res
            )
            mixed_2d  = self.feature_mixer_2d(raw_maps)                   # (B*P, M, in_res, in_res)
            if self.mixer_version == '3.0':
                # Pool back to pool_size so output dim matches version 2.0
                mixed_2d = F.adaptive_avg_pool2d(mixed_2d, (self.pool_size, self.pool_size))
            mixed_2d_flat = mixed_2d.reshape(B * P, -1).view(B, P, -1)   # (B, P, M*pool_size^2)
            x = torch.cat([scalar_feats, mixed_2d_flat], dim=-1)          # (B, P, N+M*pool_size^2)

        # ── mixed_features1.0: scalar linear mixer ─────────────────────────────
        elif self.feature_mixer is not None:
            mixed = self.feature_mixer(core_feats)                        # (B, P, M)
            x = torch.cat([core_feats, mixed], dim=-1)                    # (B, P, N+M)

        else:
            x = core_feats

        # Append raw pixels if present
        if raw_pixels is not None:
            x = torch.cat([x, raw_pixels], dim=-1)                        # (B, P, *+raw)

        # Append parallel-branch features (e.g. learnable SRM) if present
        if extra is not None:
            x = torch.cat([x, extra], dim=-1)                            # (B, P, *+extra)

        attention_weights = None

        for i, layer in enumerate(self.layers):
            attended_flat, attention_weights = layer(x)

            if i < len(self.layers) - 1:
                # Unflatten for next layer: (B, num_patches, embedding_dim)
                x = attended_flat.reshape(-1, self.num_patches, self.embedding_dim)
                x = self.norms[i](x)

        return attended_flat, attention_weights

    def get_patch_importance(self, attention_weights: torch.Tensor) -> torch.Tensor:
        """
        Compute patch importance scores from attention weights.

        Higher importance = patch attended to more by other patches.

        Args:
            attention_weights: Tensor of shape (batch_size, num_patches, num_patches)

        Returns:
            importance: Tensor of shape (batch_size, num_patches)
        """
        # Average attention received by each patch
        importance = attention_weights.mean(dim=1)  # (batch_size, num_patches)

        return importance

    def get_feature_importance_weights(self) -> torch.Tensor:
        """
        Compute per-input-feature importance via W_v @ W_input column norms.

        W_input  : input_proj.weight          shape (embedding_dim, N+M)
        W_v      : mha.in_proj_weight[2d:, :] shape (embedding_dim, embedding_dim)

        Combined = W_v @ W_input              shape (embedding_dim, N+M)
        Feature importance = L2 column norms  shape (N+M,)

        Returns:
            importance: cpu float tensor of shape (N+M,), normalized to [0, 1]
        """
        layer = self.layers[0]
        W_input = layer.input_proj.weight.detach().float()          # (D, N+M)
        embed_dim = W_input.shape[0]
        in_proj = layer.mha.in_proj_weight.detach().float()         # (3D, D)
        W_v = in_proj[2 * embed_dim:, :]                            # (D, D)
        W_combined = W_v @ W_input                                  # (D, N+M)
        col_norms = W_combined.norm(dim=0).cpu()                    # (N+M,)
        col_norms = col_norms / (col_norms.max() + 1e-8)
        return col_norms

    def get_patch_feature_importance(
        self,
        patch_features: torch.Tensor,
        attention_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Joint patch × feature importance map.

        For each image: which feature mattered in which patch?

        Args:
            patch_features:   (batch, num_patches, N+M)
            attention_weights:(batch, num_patches, num_patches)

        Returns:
            joint: (batch, num_patches, N+M)  — attention-weighted feature activations
        """
        feat_importance = self.get_feature_importance_weights().to(patch_features.device)  # (N+M,)
        # patch_features is the raw input (N dims); slice importance to match
        n = patch_features.shape[-1]
        feat_importance = feat_importance[:n]                                               # (N,)
        # Weight each feature dimension by its global importance
        weighted = patch_features.abs() * feat_importance.unsqueeze(0).unsqueeze(0)        # (B, P, N)
        # Weight each patch by how much attention it received
        patch_w = attention_weights.mean(dim=1).unsqueeze(-1)                              # (B, P, 1)
        joint = weighted * patch_w                                                          # (B, P, N+M)
        return joint
