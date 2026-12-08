"""
Generate WOW stego images from BossBase cover images.
======================================================
Implements WOW (Wavelet Obtained Weights) from:
  Holub, V. & Fridrich, J. - "Designing Steganographic Distortion Using
  Directional Filters" (IEEE WIFS 2012)

Cost function:
  For 3 directional residuals (HL, LH, HH) using Daubechies-8 filters:
    xi_k(i) = correlate(1 / (|W_k| + eps), |h_k_row| x |h_k_col|)
  Combined via p-norm with p=-1 (harmonic):
    rho(i) = 1 / (1/xi_1(i) + 1/xi_2(i) + 1/xi_3(i))

Output structure:
  /data/Datasets/Bossbase/boss_256_0.4_wow/
      data/
          real/   <-- cover images (NNNN.png)
          steg/   <-- WOW stego images  (NNNN.png)

Usage:
    python generate_wow.py --payload 0.4 --workers 8
"""

import argparse
import shutil
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.signal import convolve2d
from concurrent.futures import ProcessPoolExecutor, as_completed
import time


# ---------------------------------------------------------------------------
# Daubechies-8 wavelet filter coefficients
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
    Compute WOW per-pixel embedding cost using 3 directional DB8 residuals.

    Three first-level detail subbands (HL, LH, HH) give directional costs
    xi_1, xi_2, xi_3.  They are combined via p-norm with p=-1:
        rho = 1 / (1/xi_1 + 1/xi_2 + 1/xi_3)

    Low rho = cheap to embed (pixel is complex in at least one direction).
    High rho = expensive (pixel is smooth in all directions).
    """
    C   = cover.astype(np.float64)
    eps = 1e-10

    # First-level separable 2-D filtering
    C_H = convolve2d(C, HD.reshape(1, -1), mode='same', boundary='symm')
    C_L = convolve2d(C, HL.reshape(1, -1), mode='same', boundary='symm')

    W_HL = convolve2d(C_H, HL.reshape(-1, 1), mode='same', boundary='symm')
    W_LH = convolve2d(C_L, HD.reshape(-1, 1), mode='same', boundary='symm')
    W_HH = convolve2d(C_H, HD.reshape(-1, 1), mode='same', boundary='symm')

    # Directional costs: correlate 1/(|W|+eps) with |filter| outer product
    xi = []
    for W, h_col, h_row in [
        (W_HL, HL, HD),   # HL: low-pass cols, high-pass rows
        (W_LH, HD, HL),   # LH: high-pass cols, low-pass rows
        (W_HH, HD, HD),   # HH: high-pass both
    ]:
        R   = 1.0 / (np.abs(W) + eps)
        tmp = convolve2d(R,   np.abs(h_row).reshape(1, -1), mode='same', boundary='symm')
        xi.append(convolve2d(tmp, np.abs(h_col).reshape(-1, 1), mode='same', boundary='symm'))

    # p-norm combination with p = -1 (harmonic-like minimum)
    rho = 1.0 / (1.0/xi[0] + 1.0/xi[1] + 1.0/xi[2])
    rho = np.minimum(rho, 1e10)
    return rho


def find_lambda(rho: np.ndarray, message_length: int,
                lam_lo: float = 1e-12, lam_hi: float = 1e4,
                max_iter: int = 50) -> float:
    """Binary search for Gibbs parameter lambda."""
    def expected_changes(lam):
        expm = np.exp(np.clip(-lam * rho, -700, 0))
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
    """Embed random payload via Gibbs model (±1 changes)."""
    flat_rho = rho.flatten()
    lam      = find_lambda(flat_rho, message_length)
    expm     = np.exp(np.clip(-lam * flat_rho, -700, 0))
    beta     = expm / (1.0 + expm)

    change    = rng.random(len(flat_rho)) < beta
    direction = rng.integers(0, 2, size=len(flat_rho)) * 2 - 1

    stego_flat = cover.flatten().astype(np.int16)
    stego_flat[change] += direction[change].astype(np.int16)
    stego_flat = np.clip(stego_flat, 0, 255).astype(np.uint8)
    return stego_flat.reshape(cover.shape)


def process_image(args):
    cover_path, out_path, payload_bpp, seed = args
    try:
        cover = np.array(Image.open(cover_path).convert('L'))
        H, W  = cover.shape
        msg_len = int(np.floor(payload_bpp * H * W))

        rho   = compute_rho(cover)
        rng   = np.random.default_rng(seed)
        stego = embed(cover, rho, msg_len, rng)

        Image.fromarray(stego).save(out_path)
        return cover_path, True, None
    except Exception as e:
        return cover_path, False, str(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cover_dir', default='/data/Datasets/Bossbase/boss_256_0.4_suniward/cover',
                        help='Source cover images (PNG)')
    parser.add_argument('--out_dir',   default='/data/Datasets/Bossbase/boss_256_0.4_wow',
                        help='Output root directory')
    parser.add_argument('--payload',   type=float, default=0.4)
    parser.add_argument('--workers',   type=int,   default=8)
    parser.add_argument('--seed',      type=int,   default=42)
    parser.add_argument('--limit',     type=int,   default=None)
    args = parser.parse_args()

    cover_dir = Path(args.cover_dir)
    out_dir   = Path(args.out_dir)
    real_dir  = out_dir / 'data' / 'real'
    steg_dir  = out_dir / 'data' / 'steg'

    real_dir.mkdir(parents=True, exist_ok=True)
    steg_dir.mkdir(parents=True, exist_ok=True)

    cover_files = sorted(cover_dir.glob('*.png'))
    if args.limit:
        cover_files = cover_files[:args.limit]

    print(f'Cover images : {cover_dir}  ({len(cover_files)} files)')
    print(f'Output root  : {out_dir}')
    print(f'Payload      : {args.payload} bpp')
    print(f'Workers      : {args.workers}')

    print('\nLinking cover images → data/real/ ...')
    for cf in cover_files:
        dst = real_dir / cf.name
        if not dst.exists():
            shutil.copy2(cf, dst)
    print(f'  {len(cover_files)} cover images ready.')

    tasks = []
    for i, cf in enumerate(cover_files):
        out_path = steg_dir / cf.name
        if not out_path.exists():
            tasks.append((str(cf), str(out_path), args.payload, args.seed + i))

    if not tasks:
        print('\nAll stego images already exist. Nothing to do.')
        return

    print(f'\nEmbedding {len(tasks)} images ({len(cover_files)-len(tasks)} already done)...')
    t0 = time.time()
    done = errors = 0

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
                rate    = done / elapsed
                rem     = (len(tasks) - done) / rate if rate > 0 else 0
                print(f'  {done}/{len(tasks)}  ({rate:.1f} img/s, ~{rem:.0f}s remaining)')

    elapsed = time.time() - t0
    print(f'\nDone. {done-errors}/{done} successful in {elapsed:.0f}s')
    print(f'  data/real/ : {len(list(real_dir.glob("*.png")))} images')
    print(f'  data/steg/ : {len(list(steg_dir.glob("*.png")))} images')


if __name__ == '__main__':
    main()
