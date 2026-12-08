"""
Generate S-UNIWARD stego images from BossBase cover images.
===========================================================
Implements S-UNIWARD (Spatial Universal Wavelet Relative Distortion) from:
  Holub, Fridrich, Denemark - "Universal Distortion Function for Steganography
  in an Arbitrary Domain" (2014)

Output structure:
  /data/Datasets/Bossbase/boss_256_0.4_suniward/
      cover/   <-- symlinked or copied from source
      stego/   <-- S-UNIWARD embedded images

Usage:
    python generate_suniward.py --payload 0.4 --workers 4
"""

import argparse
import os
import shutil
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.signal import convolve2d
from concurrent.futures import ProcessPoolExecutor, as_completed
import time


# ---------------------------------------------------------------------------
# Daubechies-8 wavelet filter coefficients (analysis high-pass)
# ---------------------------------------------------------------------------
HD = np.array([
    -0.05441584224310400,
     0.31287159091446580,
    -0.67563073629801240,
     0.58535468365487390,
     0.01582910525638200,
    -0.28401554296242810,
    -0.00047248457391246,
     0.12874742662048370,
     0.01736930100180830,
    -0.04408825393079520,
    -0.01398102791739950,
     0.00874609404740610,
     0.00487035306023582,
    -0.00039174043021268,
    -0.00067544940599855,
     0.00011747678412491,
], dtype=np.float64)

HL = np.flipud(HD) * (-1.0) ** np.arange(len(HD))   # QMF low-pass


def compute_rho(cover: np.ndarray) -> np.ndarray:
    """
    Compute S-UNIWARD per-pixel embedding cost (rho) using 3-level DB8 wavelet.

    For each pixel (r,c) and each wavelet coefficient W[i,j] in detail subband b:
        contribution = |h_row[i-r]| * |h_col[j-c]| / (|W[i,j]| + eps)

    Summed over all 9 detail subbands (3 levels × {HL, LH, HH}).
    This equals: rho += correlate(1/(|W|+eps), |h_row| outer |h_col|)
    which is two separable 1-D correlations.
    """
    C = cover.astype(np.float64)
    rho = np.zeros_like(C)
    eps = 1e-10

    for _ in range(3):
        # Separable 2D filtering: rows then columns, symmetric padding
        C_H = convolve2d(C, HD.reshape(1, -1), mode='same', boundary='symm')
        C_L = convolve2d(C, HL.reshape(1, -1), mode='same', boundary='symm')

        W_HL = convolve2d(C_H, HL.reshape(-1, 1), mode='same', boundary='symm')
        W_LH = convolve2d(C_L, HD.reshape(-1, 1), mode='same', boundary='symm')
        W_HH = convolve2d(C_H, HD.reshape(-1, 1), mode='same', boundary='symm')

        # LL for next level
        C    = convolve2d(C_L, HL.reshape(-1, 1), mode='same', boundary='symm')

        # For each detail subband, accumulate distortion sensitivity via
        # separable correlation: R = 1/(|W|+eps), then correlate with |h|
        for W, h_col, h_row in [
            (W_HL, HL, HD),   # HL: low-pass cols, high-pass rows
            (W_LH, HD, HL),   # LH: high-pass cols, low-pass rows
            (W_HH, HD, HD),   # HH: high-pass both
        ]:
            R = 1.0 / (np.abs(W) + eps)
            # Correlate rows then cols with absolute filter coefficients
            # correlate = convolve with flipped kernel = convolve with |h| (|h| is symmetric in absolute value)
            tmp = convolve2d(R,   np.abs(h_row).reshape(1, -1), mode='same', boundary='symm')
            rho += convolve2d(tmp, np.abs(h_col).reshape(-1, 1), mode='same', boundary='symm')

    # Clip at 1e8 to avoid numerical issues at flat regions
    rho = np.minimum(rho, 1e8)
    return rho


def find_lambda(rho: np.ndarray, message_length: int,
                lam_lo: float = 1e-6, lam_hi: float = 1e4,
                max_iter: int = 50) -> float:
    """
    Binary search for the Gibbs parameter lambda such that
    sum_i beta_i(lambda) = message_length, where
    beta_i = exp(-lambda * rho_i) / (1 + exp(-lambda * rho_i)).
    """
    def expected_changes(lam):
        expm = np.exp(-lam * rho)
        return np.sum(expm / (1.0 + expm))

    for _ in range(max_iter):
        lam_mid = (lam_lo + lam_hi) / 2.0
        ec = expected_changes(lam_mid)
        if ec < message_length:
            lam_hi = lam_mid
        else:
            lam_lo = lam_mid
        if abs(ec - message_length) < 0.5:
            break

    return (lam_lo + lam_hi) / 2.0


def embed(cover: np.ndarray, rho: np.ndarray,
          message_length: int, rng: np.random.Generator) -> np.ndarray:
    """
    Embed a random payload using the Gibbs/probability model.

    Each pixel i is changed by ±1 with probability beta_i, where beta_i is
    chosen so that sum(beta_i) = message_length.  ±1 is selected with equal
    probability (0.5 / 0.5), which matches S-UNIWARD's symmetric distortion.
    """
    flat_rho = rho.flatten()
    lam = find_lambda(flat_rho, message_length)

    expm = np.exp(-lam * flat_rho)
    beta = expm / (1.0 + expm)   # per-pixel change probability

    # Draw change decisions
    change = rng.random(len(flat_rho)) < beta
    direction = rng.integers(0, 2, size=len(flat_rho)) * 2 - 1  # ±1

    stego_flat = cover.flatten().astype(np.int16)
    stego_flat[change] += direction[change].astype(np.int16)
    stego_flat = np.clip(stego_flat, 0, 255).astype(np.uint8)

    return stego_flat.reshape(cover.shape)


def process_image(args):
    cover_path, out_path, payload_bpp, seed = args
    try:
        cover = np.array(Image.open(cover_path).convert('L'))
        H, W = cover.shape
        message_length = int(np.floor(payload_bpp * H * W))

        rho = compute_rho(cover)
        rng = np.random.default_rng(seed)
        stego = embed(cover, rho, message_length, rng)

        Image.fromarray(stego).save(out_path)
        return cover_path, True, None
    except Exception as e:
        return cover_path, False, str(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cover_dir', default='/data/Datasets/Bossbase/boss_256_0.4/cover')
    parser.add_argument('--out_dir',   default='/data/Datasets/Bossbase/boss_256_0.4_suniward')
    parser.add_argument('--payload',   type=float, default=0.4, help='Bits per pixel')
    parser.add_argument('--workers',   type=int,   default=4)
    parser.add_argument('--seed',      type=int,   default=42)
    parser.add_argument('--limit',     type=int,   default=None, help='Process only first N images (debug)')
    args = parser.parse_args()

    cover_dir = Path(args.cover_dir)
    out_dir   = Path(args.out_dir)
    stego_dir = out_dir / 'stego'
    out_cover = out_dir / 'cover'

    stego_dir.mkdir(parents=True, exist_ok=True)
    out_cover.mkdir(parents=True, exist_ok=True)

    cover_files = sorted(cover_dir.glob('*.png'))
    if args.limit:
        cover_files = cover_files[:args.limit]

    print(f'Cover images : {cover_dir}  ({len(cover_files)} files)')
    print(f'Output stego : {stego_dir}')
    print(f'Payload      : {args.payload} bpp')
    print(f'Workers      : {args.workers}')

    # Copy cover images to output (fast symlink-like copy using hard link)
    print('\nLinking cover images...')
    for cf in cover_files:
        dst = out_cover / cf.name
        if not dst.exists():
            shutil.copy2(cf, dst)
    print(f'  {len(cover_files)} cover images ready.')

    # Build task list — skip already-done files
    tasks = []
    for i, cf in enumerate(cover_files):
        out_path = stego_dir / cf.name
        if not out_path.exists():
            tasks.append((str(cf), str(out_path), args.payload, args.seed + i))

    if not tasks:
        print('\nAll stego images already exist. Nothing to do.')
        return

    print(f'\nEmbedding {len(tasks)} images ({len(cover_files)-len(tasks)} already done)...')
    t0 = time.time()
    done = 0
    errors = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_image, t): t for t in tasks}
        for fut in as_completed(futures):
            path, ok, err = fut.result()
            done += 1
            if not ok:
                errors += 1
                print(f'  ERROR {Path(path).name}: {err}')
            if done % 500 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                rate = done / elapsed
                remaining = (len(tasks) - done) / rate if rate > 0 else 0
                print(f'  {done}/{len(tasks)}  ({rate:.1f} img/s, ~{remaining:.0f}s remaining)')

    elapsed = time.time() - t0
    print(f'\nDone. {done-errors}/{done} successful in {elapsed:.0f}s')
    print(f'Dataset at: {out_dir}')
    print(f'  cover/ : {len(list(out_cover.glob("*.png")))} images')
    print(f'  stego/ : {len(list(stego_dir.glob("*.png")))} images')


if __name__ == '__main__':
    main()
