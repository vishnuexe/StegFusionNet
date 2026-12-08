"""
GPU-Accelerated Handcrafted Feature Extraction

All operations run as batched PyTorch calls on whatever device the input
tensor lives on (CUDA if patches are moved there before calling).

Replaces the original per-patch cv2 / numpy / pywt loops with vectorised
F.conv2d / torch.fft operations, enabling full GPU utilisation during
feature precomputation.

Public API (unchanged from the original):
    extract_features_batch(patches) -> torch.Tensor  (num_patches, num_features)
    extract_features(patch)         -> np.ndarray    (num_features,)   [compat]
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List


# ── Kernel helpers ─────────────────────────────────────────────────────────────

def _gaussian_kernel(kernel_size: int, sigma: float,
                     device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return a (1, 1, kH, kW) normalised 2-D Gaussian kernel."""
    if sigma <= 0:
        # Match OpenCV auto-sigma: 0.3 * ((ksize-1)*0.5 - 1) + 0.8
        sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - kernel_size // 2
    g = torch.exp(-coords ** 2 / (2.0 * sigma ** 2))
    kernel_2d = g.unsqueeze(0) * g.unsqueeze(1)          # outer product (kH, kW)
    kernel_2d = kernel_2d / kernel_2d.sum()
    return kernel_2d.unsqueeze(0).unsqueeze(0)            # (1, 1, kH, kW)


# ── Main extractor ─────────────────────────────────────────────────────────────

class HandcraftedFeatureExtractor:
    """Extract handcrafted features from a batch of patches using GPU ops."""

    def __init__(self, config: Dict):
        self.config      = config['features']
        self.is_grayscale = config['dataset']['grayscale']
        self.feature_names = self._get_feature_names()
        self.num_features  = self._compute_feature_dimension()
        self.num_feature_maps = self._compute_num_feature_maps()

    # ── Config helpers ──────────────────────────────────────────────────────

    def _low_pass_enabled(self) -> bool:
        return (
            self.config.get('low_pass', {}).get('enabled', False)
            or bool(self.config.get('use_low_pass', False))
        )

    _SRM_NUM_FILTERS = 5   # KB, H3, V3, D2, A2
    _SRM_COOC_T      = 2   # truncation for co-occurrence: integer range ±T → (2T+1)=5 bins
    _MOMENT_NAMES    = ('mean', 'std', 'meanabs')   # per-cell moments (option 1)

    def _compute_num_feature_maps(self) -> int:
        """Return the number of 2D feature maps produced (one per enabled feature type)."""
        n = 0
        if self.config['use_fft']:                              n += 1
        if self.config['use_ycbcr'] and not self.is_grayscale:  n += 3
        if self.config['use_hsv']   and not self.is_grayscale:  n += 3
        if self.config['use_rich_filters']:                     n += 6
        if self.config['use_laplacian']:                        n += 1
        if self.config['use_noise_residual']:                   n += 1
        if self.config['use_haar_wavelet']:                     n += 1
        if self._low_pass_enabled():                            n += 1
        if self.config.get('use_srm', False):                  n += self._SRM_NUM_FILTERS
        return n

    def _compute_feature_dimension(self) -> int:
        ps = self._pool_size()
        if ps > 0:
            agg = ps * ps * (len(self._MOMENT_NAMES) if self._moment_pooling() else 1)
        else:
            agg = len(self.config['aggregation'])
        n = 0
        if self.config['use_fft']:                             n += 1 * agg
        if self.config['use_ycbcr'] and not self.is_grayscale: n += 3 * agg
        if self.config['use_hsv']   and not self.is_grayscale: n += 3 * agg
        if self.config['use_rich_filters']:                    n += 6 * agg
        if self.config['use_laplacian']:                       n += 1 * agg
        if self.config['use_noise_residual']:                  n += 1 * agg
        if self.config['use_haar_wavelet']:                    n += 1 * agg
        if self._low_pass_enabled():                           n += 1 * agg
        if self.config.get('use_srm', False):                 n += self._SRM_NUM_FILTERS * agg
        if self.config.get('use_cooccurrence', False):
            T_bins = 2 * self._SRM_COOC_T + 1               # 5
            n += self._SRM_NUM_FILTERS * 2 * T_bins * T_bins # 5 filters × 2 dirs × 25 = 250
        return n

    def _get_feature_names(self) -> List[str]:
        names = []
        if self.config['use_fft']:                             names.append('fft')
        if self.config['use_ycbcr'] and not self.is_grayscale: names.append('ycbcr')
        if self.config['use_hsv']   and not self.is_grayscale: names.append('hsv')
        if self.config['use_rich_filters']:
            names.extend(['grad_x', 'grad_y', 'min_filter',
                          'max_filter', 'diff_h', 'diff_v'])
        if self.config['use_laplacian']:                       names.append('laplacian')
        if self.config['use_noise_residual']:                  names.append('noise_resid')
        if self.config['use_haar_wavelet']:                    names.append('haar_hh')
        if self._low_pass_enabled():                           names.append('low_pass')
        if self.config.get('use_srm', False):
            names.extend(['srm_kb', 'srm_h3', 'srm_v3', 'srm_d2', 'srm_a2'])
        if self.config.get('use_cooccurrence', False):
            for d in ['h', 'v']:
                for fi in range(self._SRM_NUM_FILTERS):
                    names.append(f'cooc_{d}_f{fi}')
        return names

    # ── Pre-processing ──────────────────────────────────────────────────────

    def _to_gray(self, patches: torch.Tensor) -> torch.Tensor:
        """(N, C, H, W) normalized [-1,1] → (N, 1, H, W) grayscale [0, 1]."""
        if patches.shape[1] == 3:
            gray = (0.299 * patches[:, 0:1]
                  + 0.587 * patches[:, 1:2]
                  + 0.114 * patches[:, 2:3])
        else:
            gray = patches[:, 0:1]
        return gray * 0.5 + 0.5   # [-1, 1] → [0, 1]

    # ── Spatial aggregation ─────────────────────────────────────────────────

    def _pool_size(self) -> int:
        """Return spatial_pooling grid size (0 = use scalar statistics)."""
        return int(self.config.get('spatial_pooling', 0))

    def _moment_pooling(self) -> bool:
        """Option 1: per-cell [mean, std, mean|·|] instead of mean-only avg pool.

        Average pooling returns the spatial *mean* of each residual cell, which
        is ≈0 for high-pass residuals on both cover and stego — nulling exactly
        the low-payload embedding signal. Per-cell std / mean-abs capture the
        residual *energy*, which is where the discriminative signal lives.
        """
        return bool(self.config.get('moment_pooling', False))

    def _moment_pool(self, x: torch.Tensor, ps: int) -> torch.Tensor:
        """(N, 1, H, W) → (N, M*ps*ps) per-cell moments [mean, std, mean|·|].

        std is computed per cell as sqrt(E[x²] − E[x]²) using two avg-pools,
        which matches the adaptive_avg_pool2d cell boundaries exactly.
        """
        mean = F.adaptive_avg_pool2d(x,       (ps, ps))   # (N, 1, ps, ps)
        msq  = F.adaptive_avg_pool2d(x * x,   (ps, ps))   # E[x²]
        var  = (msq - mean * mean).clamp(min=0.0)
        std  = torch.sqrt(var + 1e-12)
        mabs = F.adaptive_avg_pool2d(x.abs(), (ps, ps))   # E[|x|]
        out  = torch.cat([mean, std, mabs], dim=1)        # (N, 3, ps, ps)
        return out.reshape(x.shape[0], -1)                # (N, 3*ps*ps)

    def _aggregate(self, x: torch.Tensor) -> torch.Tensor:
        """
        (N, 1, H, W) or (N, H, W) → (N, values_per_feature).

        If config.features.spatial_pooling = P (e.g. 4):
            adaptive_avg_pool2d → (N, P*P)  — preserves coarse spatial layout
        Otherwise:
            scalar statistics [mean, std, …] as before → (N, n_agg)
        """
        ps = self._pool_size()
        if ps > 0:
            # Ensure 4-D
            if x.dim() == 3:
                x = x.unsqueeze(1)           # (N, H, W) → (N, 1, H, W)
            elif x.dim() == 2:
                x = x.unsqueeze(1).unsqueeze(1)
            if self._moment_pooling():
                return self._moment_pool(x, ps)            # (N, 3*ps*ps)
            pooled = F.adaptive_avg_pool2d(x, (ps, ps))   # (N, 1, ps, ps)
            return pooled.reshape(x.shape[0], -1)          # (N, ps*ps)

        # ── Original scalar-statistic path ──────────────────────────────────
        x = x.reshape(x.shape[0], -1)   # (N, H*W)
        parts = []
        for agg in self.config['aggregation']:
            if   agg == 'mean':   parts.append(x.mean(dim=1, keepdim=True))
            elif agg == 'std':    parts.append(x.std(dim=1, correction=0, keepdim=True))
            elif agg == 'min':    parts.append(x.min(dim=1, keepdim=True).values)
            elif agg == 'max':    parts.append(x.max(dim=1, keepdim=True).values)
            elif agg == 'median': parts.append(x.median(dim=1, keepdim=True).values)
        return torch.cat(parts, dim=1)   # (N, n_agg)

    # ── Feature maps ────────────────────────────────────────────────────────

    def _fft(self, gray: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) → (N, H, W) log-magnitude centred FFT."""
        f = torch.fft.fft2(gray.squeeze(1))
        f = torch.fft.fftshift(f, dim=(-2, -1))
        return torch.log(f.abs() + 1e-8)

    def _rich_filters(self, gray: torch.Tensor) -> Dict[str, torch.Tensor]:
        """(N, 1, H, W) → dict of six (N, 1, H, W) feature maps."""
        dev, dt = gray.device, gray.dtype
        kx = torch.tensor([[[[1., 0., -1.]]]], device=dev, dtype=dt)
        ky = torch.tensor([[[[1.], [0.], [-1.]]]], device=dev, dtype=dt)
        return {
            'grad_x':     F.conv2d(gray, kx, padding=(0, 1)),
            'grad_y':     F.conv2d(gray, ky, padding=(1, 0)),
            'min_filter': -F.max_pool2d(-gray, kernel_size=3, stride=1, padding=1),
            'max_filter':  F.max_pool2d( gray, kernel_size=3, stride=1, padding=1),
            'diff_h': F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1, 0, 0)),
            'diff_v': F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1)),
        }

    def _laplacian(self, gray: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) → (N, 1, H, W) |Laplacian of Gaussian|."""
        dev, dt = gray.device, gray.dtype
        g3  = _gaussian_kernel(3, 0, dev, dt)
        lap = torch.tensor([[[[0.,  1., 0.],
                               [1., -4., 1.],
                               [0.,  1., 0.]]]], device=dev, dtype=dt)
        return F.conv2d(F.conv2d(gray, g3, padding=1), lap, padding=1).abs()

    def _noise_residual(self, gray: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) → (N, 1, H, W) median-filter noise residual."""
        N, C, H, W = gray.shape
        # Gather 3×3 neighbourhood for every pixel: (N, 9, H*W)
        windows = F.unfold(gray, kernel_size=3, padding=1)
        median  = windows.permute(0, 2, 1).median(dim=-1).values.view(N, 1, H, W)
        return (gray - median).abs()

    def _haar_hh(self, gray: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) → (N, 1, H, W) Haar HH diagonal band (upsampled)."""
        N, C, H, W = gray.shape
        dev, dt = gray.device, gray.dtype
        s2 = 2.0 ** 0.5
        hi_row = torch.tensor([[-1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 1, 2)
        hi_col = torch.tensor([[-1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 2, 1)
        hx = F.conv2d(gray, hi_row, stride=(1, 2))   # (N, 1, H, W//2)
        hh = F.conv2d(hx,   hi_col, stride=(2, 1))   # (N, 1, H//2, W//2)
        return F.interpolate(hh.abs(), size=(H, W),
                             mode='bilinear', align_corners=False)

    def _haar_all(self, gray: torch.Tensor) -> dict:
        """
        (N, 1, H, W) → dict of (N, 1, H, W) for all 4 Haar subbands (upsampled).

        Returns:
            dict with keys 'LL', 'LH', 'HL', 'HH', each containing a tensor
            of shape (N, 1, H, W).
        """
        N, C, H, W = gray.shape
        dev, dt = gray.device, gray.dtype
        s2 = 2.0 ** 0.5

        # Low-pass and high-pass filter kernels
        lo_row = torch.tensor([[1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 1, 2)
        hi_row = torch.tensor([[-1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 1, 2)
        lo_col = torch.tensor([[1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 2, 1)
        hi_col = torch.tensor([[-1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 2, 1)

        # First apply row-wise filtering with downsampling
        lx = F.conv2d(gray, lo_row, stride=(1, 2))   # (N, 1, H, W//2)
        hx = F.conv2d(gray, hi_row, stride=(1, 2))   # (N, 1, H, W//2)

        # Then apply column-wise filtering with downsampling
        ll = F.conv2d(lx, lo_col, stride=(2, 1))     # (N, 1, H//2, W//2) - LL
        lh = F.conv2d(lx, hi_col, stride=(2, 1))     # (N, 1, H//2, W//2) - LH
        hl = F.conv2d(hx, lo_col, stride=(2, 1))     # (N, 1, H//2, W//2) - HL
        hh = F.conv2d(hx, hi_col, stride=(2, 1))     # (N, 1, H//2, W//2) - HH

        # Upsample all subbands back to original size
        return {
            'LL': F.interpolate(ll.abs(), size=(H, W), mode='bilinear', align_corners=False),
            'LH': F.interpolate(lh.abs(), size=(H, W), mode='bilinear', align_corners=False),
            'HL': F.interpolate(hl.abs(), size=(H, W), mode='bilinear', align_corners=False),
            'HH': F.interpolate(hh.abs(), size=(H, W), mode='bilinear', align_corners=False),
        }

    def _haar_ll(self, gray: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) → (N, 1, H, W) Haar LL approximation band (upsampled)."""
        N, C, H, W = gray.shape
        dev, dt = gray.device, gray.dtype
        s2 = 2.0 ** 0.5
        lo_row = torch.tensor([[1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 1, 2)
        lo_col = torch.tensor([[1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 2, 1)
        lx = F.conv2d(gray, lo_row, stride=(1, 2))   # (N, 1, H, W//2)
        ll = F.conv2d(lx,   lo_col, stride=(2, 1))   # (N, 1, H//2, W//2)
        return F.interpolate(ll.abs(), size=(H, W),
                             mode='bilinear', align_corners=False)

    def _haar_lh(self, gray: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) → (N, 1, H, W) Haar LH horizontal detail band (upsampled)."""
        N, C, H, W = gray.shape
        dev, dt = gray.device, gray.dtype
        s2 = 2.0 ** 0.5
        lo_row = torch.tensor([[1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 1, 2)
        hi_col = torch.tensor([[-1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 2, 1)
        lx = F.conv2d(gray, lo_row, stride=(1, 2))   # (N, 1, H, W//2)
        lh = F.conv2d(lx,   hi_col, stride=(2, 1))   # (N, 1, H//2, W//2)
        return F.interpolate(lh.abs(), size=(H, W),
                             mode='bilinear', align_corners=False)

    def _haar_hl(self, gray: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) → (N, 1, H, W) Haar HL vertical detail band (upsampled)."""
        N, C, H, W = gray.shape
        dev, dt = gray.device, gray.dtype
        s2 = 2.0 ** 0.5
        hi_row = torch.tensor([[-1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 1, 2)
        lo_col = torch.tensor([[1. / s2, 1. / s2]],
                               device=dev, dtype=dt).view(1, 1, 2, 1)
        hx = F.conv2d(gray, hi_row, stride=(1, 2))   # (N, 1, H, W//2)
        hl = F.conv2d(hx,   lo_col, stride=(2, 1))   # (N, 1, H//2, W//2)
        return F.interpolate(hl.abs(), size=(H, W),
                             mode='bilinear', align_corners=False)

    def _low_pass(self, gray: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) → (N, 1, H, W) Gaussian low-pass filtered."""
        lp  = self.config.get('low_pass', {})
        k   = lp.get('kernel_size', 5)
        s   = lp.get('sigma', 0)
        ker = _gaussian_kernel(k, s, gray.device, gray.dtype)
        return F.conv2d(gray, ker, padding=k // 2)

    def _srm_residuals(self, gray: torch.Tensor) -> torch.Tensor:
        """
        Apply a bank of 5 fixed SRM high-pass filters and return truncated residuals.

        Filters (all tuned for content-adaptive steganography detection):
          1. KB   — 3×3 square 2nd-order (all-direction)
          2. H3   — 3rd-order horizontal 4-tap [-1, 3, -3, 1]
          3. V3   — 3rd-order vertical   4-tap [-1, 3, -3, 1]^T
          4. D2   — diagonal 2nd-order (NE–SW)
          5. A2   — anti-diagonal 2nd-order (NW–SE)

        Each response is truncated to [-T, T] (T=4) to suppress content while
        preserving modification peaks.

        Args:
            gray: (N, 1, H, W) grayscale patches in [0, 1]

        Returns:
            (N, 5, H, W) float tensor of truncated residuals
        """
        dev, dt = gray.device, gray.dtype
        T = 4.0
        residuals = []

        # 1. KB — square 2nd-order 3×3
        kb = torch.tensor([[-1.,  2., -1.],
                            [ 2., -4.,  2.],
                            [-1.,  2., -1.]], device=dev, dtype=dt).view(1, 1, 3, 3) / 4.0
        residuals.append(F.conv2d(gray, kb, padding=1).clamp(-T, T))

        # 2. H3 — 3rd-order horizontal [-1, 3, -3, 1] / 2
        #    Asymmetric pad: left=1, right=2 → output W unchanged
        h3 = torch.tensor([[-1., 3., -3., 1.]], device=dev, dtype=dt).view(1, 1, 1, 4) / 2.0
        residuals.append(F.conv2d(F.pad(gray, (1, 2, 0, 0)), h3).clamp(-T, T))

        # 3. V3 — 3rd-order vertical [-1, 3, -3, 1]^T / 2
        #    Asymmetric pad: top=1, bottom=2 → output H unchanged
        v3 = torch.tensor([[-1.], [3.], [-3.], [1.]], device=dev, dtype=dt).view(1, 1, 4, 1) / 2.0
        residuals.append(F.conv2d(F.pad(gray, (0, 0, 1, 2)), v3).clamp(-T, T))

        # 4. D2 — diagonal 2nd-order (NE–SW)
        d2 = torch.tensor([[-1.,  0.,  1.],
                            [ 0.,  0.,  0.],
                            [ 1.,  0., -1.]], device=dev, dtype=dt).view(1, 1, 3, 3) / 2.0
        residuals.append(F.conv2d(gray, d2, padding=1).clamp(-T, T))

        # 5. A2 — anti-diagonal 2nd-order (NW–SE)
        a2 = torch.tensor([[ 1.,  0., -1.],
                            [ 0.,  0.,  0.],
                            [-1.,  0.,  1.]], device=dev, dtype=dt).view(1, 1, 3, 3) / 2.0
        residuals.append(F.conv2d(gray, a2, padding=1).clamp(-T, T))

        return torch.cat(residuals, dim=1)   # (N, 5, H, W)

    def _cooccurrence_batch(self, gray: torch.Tensor) -> torch.Tensor:
        """
        2D co-occurrence features of SRM residuals (PSRM-style).

        For each of the 5 SRM filters, compute horizontal and vertical
        co-occurrence matrices of the truncated residuals (T=2 → 5 bins).
        Each matrix is symmetrized and normalized, then flattened.

        Args:
            gray: (N, 1, H, W) in [0, 1]

        Returns:
            (N, 250) float tensor — 5 filters × 2 directions × 25 values
        """
        T      = self._SRM_COOC_T      # 2
        T_bins = 2 * T + 1             # 5
        Nf     = self._SRM_NUM_FILTERS  # 5
        N      = gray.shape[0]
        dev    = gray.device

        srm   = self._srm_residuals(gray)                    # (N, 5, H, W) in [-4,4]
        r_int = srm.clamp(-T, T).round().long() + T          # (N, 5, H, W), values [0,4]

        cooc_parts = []
        for direction in ('h', 'v'):
            if direction == 'h':
                r1 = r_int[:, :, :, :-1]                     # (N, 5, H, W-1)
                r2 = r_int[:, :, :, 1:]
            else:
                r1 = r_int[:, :, :-1, :]                     # (N, 5, H-1, W)
                r2 = r_int[:, :, 1:,  :]

            idx     = (r1 * T_bins + r2).reshape(N, Nf, -1)  # (N, 5, n_pairs)
            n_pairs = idx.shape[-1]
            cooc    = torch.zeros(N, Nf, T_bins * T_bins,
                                  device=dev, dtype=torch.float32)
            cooc.scatter_add_(2, idx,
                              torch.ones(N, Nf, n_pairs,
                                         device=dev, dtype=torch.float32))
            cooc = cooc.view(N, Nf, T_bins, T_bins)
            cooc = (cooc + cooc.transpose(-1, -2)) / 2.0     # symmetrize
            cooc = cooc / cooc.sum(dim=(-1, -2), keepdim=True).clamp(min=1.0)  # normalize
            cooc_parts.append(cooc.view(N, -1))               # (N, 5*25=125)

        return torch.cat(cooc_parts, dim=1)                   # (N, 250)

    # ── Public API ──────────────────────────────────────────────────────────

    def extract_features_batch(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Extract features from a batch of patches on the same device as input.

        Args:
            patches: (num_patches, C, H, W) float tensor, normalized to [-1, 1].
                     Move to GPU before calling to get GPU-accelerated extraction.

        Returns:
            (num_patches, num_features) float32 tensor on the same device.
        """
        patches = patches.float()
        gray    = self._to_gray(patches)   # (N, 1, H, W)

        features = []

        if self.config['use_fft']:
            features.append(self._aggregate(self._fft(gray)))

        # YCbCr / HSV skipped for grayscale (no GPU impl needed for current config)
        # They would require colour patches (is_grayscale=False) which the current
        # config does not use.  Add torch-based colour conversions here if needed.

        if self.config['use_rich_filters']:
            rich = self._rich_filters(gray)
            for key in ['grad_x', 'grad_y', 'min_filter',
                        'max_filter', 'diff_h', 'diff_v']:
                features.append(self._aggregate(rich[key]))

        if self.config['use_laplacian']:
            features.append(self._aggregate(self._laplacian(gray)))

        if self.config['use_noise_residual']:
            features.append(self._aggregate(self._noise_residual(gray)))

        if self.config['use_haar_wavelet']:
            features.append(self._aggregate(self._haar_hh(gray)))

        if self._low_pass_enabled():
            features.append(self._aggregate(self._low_pass(gray)))

        if self.config.get('use_srm', False):
            srm = self._srm_residuals(gray)          # (N, 5, H, W)
            for c in range(srm.shape[1]):
                features.append(self._aggregate(srm[:, c:c+1]))

        if self.config.get('use_cooccurrence', False):
            features.append(self._cooccurrence_batch(gray))

        return torch.cat(features, dim=1)   # (N, num_features)

    def extract_features_srm_first_batch(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Option C: SRM-first pipeline.

        Apply 5 fixed SRM high-pass filters to the patch, then run the full HC
        feature extractor independently on each residual channel, and mean-pool
        across the 5 channels.

        SRM residuals are in [-4, 4]; we rescale to [-1, 1] before passing to
        extract_features_batch (which internally calls _to_gray: x*0.5+0.5 → [0,1]).

        Args:
            patches: (N, C, H, W) float tensor, normalised to [-1, 1].

        Returns:
            (N, F) float32 tensor — same feature dimension as pool8 no-SRM.
        """
        patches = patches.float()
        gray    = self._to_gray(patches)          # (N, 1, H, W) in [0, 1]
        srm     = self._srm_residuals(gray)       # (N, 5, H, W) in [-4, 4]
        channel_feats = []
        for c in range(srm.shape[1]):
            ch = srm[:, c:c+1] / 4.0             # (N, 1, H, W) in [-1, 1]
            channel_feats.append(self.extract_features_batch(ch))
        return torch.stack(channel_feats).mean(dim=0)   # (N, F)

    def extract_feature_maps_pooled_batch(self, patches: torch.Tensor,
                                           override_ps: int = None) -> torch.Tensor:
        """
        Extract spatially-pooled 2D feature maps from a batch of patches.

        Unlike extract_features_batch (which flattens each map to a 1-D vector),
        this method returns all enabled feature maps as a stacked 4-D tensor so
        that downstream learnable modules (e.g. a Conv2d) can operate on the
        spatial structure.

        Args:
            patches:     (num_patches, C, H, W) float tensor, normalised to [-1, 1].
            override_ps: If given, pool each map to this resolution instead of the
                         config spatial_pooling value.  Useful for the Mixed-Features
                         3.0 mixer that operates at higher resolution (e.g. 8×8).

        Returns:
            (num_patches, K, ps, ps) float32 tensor on the same device,
            where K = num_feature_maps and ps = override_ps or spatial_pooling.

        Requires spatial_pooling > 0 in config (or override_ps provided).
        """
        ps = override_ps if override_ps is not None else self._pool_size()
        assert ps > 0, "extract_feature_maps_pooled_batch requires spatial_pooling > 0"
        patches = patches.float()
        gray    = self._to_gray(patches)   # (N, 1, H, W)

        maps = []

        if self.config['use_fft']:
            fft = self._fft(gray)          # (N, H, W)
            if fft.dim() == 3:
                fft = fft.unsqueeze(1)     # (N, 1, H, W)
            maps.append(F.adaptive_avg_pool2d(fft, (ps, ps)))   # (N, 1, ps, ps)

        if self.config['use_rich_filters']:
            rich = self._rich_filters(gray)
            for key in ['grad_x', 'grad_y', 'min_filter', 'max_filter', 'diff_h', 'diff_v']:
                maps.append(F.adaptive_avg_pool2d(rich[key], (ps, ps)))  # (N, 1, ps, ps)

        if self.config['use_laplacian']:
            maps.append(F.adaptive_avg_pool2d(self._laplacian(gray),       (ps, ps)))

        if self.config['use_noise_residual']:
            maps.append(F.adaptive_avg_pool2d(self._noise_residual(gray),  (ps, ps)))

        if self.config['use_haar_wavelet']:
            maps.append(F.adaptive_avg_pool2d(self._haar_hh(gray),         (ps, ps)))

        if self._low_pass_enabled():
            maps.append(F.adaptive_avg_pool2d(self._low_pass(gray),        (ps, ps)))

        if self.config.get('use_srm', False):
            srm = self._srm_residuals(gray)          # (N, 5, H, W)
            for c in range(srm.shape[1]):
                maps.append(F.adaptive_avg_pool2d(srm[:, c:c+1], (ps, ps)))

        # Concatenate along the channel axis: (N, K, ps, ps)
        return torch.cat(maps, dim=1)

    def extract_features(self, patch: torch.Tensor) -> np.ndarray:
        """Single-patch wrapper for backward compatibility. Returns numpy array."""
        return self.extract_features_batch(patch.unsqueeze(0)).squeeze(0).cpu().numpy()

    # ── Visualization helpers (single-image tensor → 2-D numpy) ────────────

    def _image_to_gray_batch(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """
        Convert (C, H, W) or (N, C, H, W) image tensor to (N, 1, H, W) gray.

        The input may be [-1, 1] normalized; output is [0, 1] grayscale.
        """
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)  # (C, H, W) → (1, C, H, W)
        return self._to_gray(image_tensor.float())

    def _compute_fft(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(C, H, W) tensor → 2-D FFT log-magnitude numpy array."""
        gray = self._image_to_gray_batch(image_tensor)
        result = self._fft(gray)
        return result.squeeze().cpu().numpy()

    def _compute_ycbcr(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(3, H, W) RGB tensor → (H, W, 3) YCbCr numpy array."""
        if image_tensor.dim() == 3:
            arr = image_tensor.cpu().numpy()
        else:
            arr = image_tensor.squeeze(0).cpu().numpy()
        arr = np.clip(arr * 0.5 + 0.5, 0.0, 1.0)  # [-1, 1] → [0, 1]
        arr = (arr * 255).astype(np.uint8).transpose(1, 2, 0)  # (C, H, W) → (H, W, C)
        import cv2
        return cv2.cvtColor(arr, cv2.COLOR_RGB2YCrCb).astype(np.float32) / 255.0

    def _compute_hsv(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(3, H, W) RGB tensor → (H, W, 3) HSV numpy array."""
        if image_tensor.dim() == 3:
            arr = image_tensor.cpu().numpy()
        else:
            arr = image_tensor.squeeze(0).cpu().numpy()
        arr = np.clip(arr * 0.5 + 0.5, 0.0, 1.0)  # [-1, 1] → [0, 1]
        arr = (arr * 255).astype(np.uint8).transpose(1, 2, 0)  # (C, H, W) → (H, W, C)
        import cv2
        return cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0

    def _compute_rich_filters(self, image_tensor: torch.Tensor) -> dict:
        """(C, H, W) tensor → dict of 2-D numpy arrays for rich filters."""
        gray = self._image_to_gray_batch(image_tensor)
        rich = self._rich_filters(gray)
        return {k: v.squeeze().cpu().numpy() for k, v in rich.items()}

    def _compute_laplacian(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(C, H, W) tensor → 2-D Laplacian numpy array."""
        gray = self._image_to_gray_batch(image_tensor)
        result = self._laplacian(gray)
        return result.squeeze().cpu().numpy()

    def _compute_noise_residual(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(C, H, W) tensor → 2-D noise residual numpy array."""
        gray = self._image_to_gray_batch(image_tensor)
        result = self._noise_residual(gray)
        return result.squeeze().cpu().numpy()

    def _compute_haar_hh(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(C, H, W) tensor → 2-D Haar HH diagonal detail numpy array."""
        gray = self._image_to_gray_batch(image_tensor)
        result = self._haar_hh(gray)
        return result.squeeze().cpu().numpy()

    def _compute_haar_all(self, image_tensor: torch.Tensor) -> dict:
        """
        (C, H, W) tensor → dict of 2-D numpy arrays for all 4 Haar subbands.

        Returns:
            dict with keys 'LL', 'LH', 'HL', 'HH', each containing a 2-D numpy array.
        """
        gray = self._image_to_gray_batch(image_tensor)
        result = self._haar_all(gray)
        return {k: v.squeeze().cpu().numpy() for k, v in result.items()}

    def _compute_haar_ll(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(C, H, W) tensor → 2-D Haar LL approximation numpy array."""
        gray = self._image_to_gray_batch(image_tensor)
        result = self._haar_ll(gray)
        return result.squeeze().cpu().numpy()

    def _compute_haar_lh(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(C, H, W) tensor → 2-D Haar LH horizontal detail numpy array."""
        gray = self._image_to_gray_batch(image_tensor)
        result = self._haar_lh(gray)
        return result.squeeze().cpu().numpy()

    def _compute_haar_hl(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(C, H, W) tensor → 2-D Haar HL vertical detail numpy array."""
        gray = self._image_to_gray_batch(image_tensor)
        result = self._haar_hl(gray)
        return result.squeeze().cpu().numpy()

    def _compute_low_pass(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(C, H, W) tensor → 2-D low-pass filtered numpy array."""
        gray = self._image_to_gray_batch(image_tensor)
        result = self._low_pass(gray)
        return result.squeeze().cpu().numpy()
