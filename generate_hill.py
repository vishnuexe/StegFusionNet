"""
Generate HILL stego images from BossBase cover images.
=======================================================
Implements HILL (Highly Undetectable steGanography via Low-pass filtering):
  Li, Wang, Zhang, Li, Zhang - "A New Cost Function for Spatial Image
  Steganography" (ICIP 2014)

Cost function:
  1. r      = |cover * H1|          (3x3 high-pass abs residual)
  2. w      = 1 / (r + eps)         (reciprocal: smooth pixels are expensive)
  3. rho    = L15 * (L3 * w)        (doubly smoothed cost map)

Embedding: identical to S-UNIWARD (Gibbs/STC probability model, ±1 changes).

Output structure:
  /data/Datasets/Bossbase/boss_256_0.4_hill/
      data/
          real/   <-- cover images (NNNN.png)
          steg/   <-- HILL stego images (NNNN_stego.png)

Usage:
    python generate_hill.py --payload 0.4 --workers 8
"""

import argparse
import shutil
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import convolve
from concurrent.futures import ProcessPoolExecutor, as_completed
import time


# ── HILL filter kernels ───────────────────────────────────────────────────────

# 3×3 second-order high-pass (standard HILL H1)
H1 = np.array([
    [-1,  2, -1],
    [ 2, -4,  2],
    [-1,  2, -1],
], dtype=np.float64)

# 3×3 uniform low-pass
L3 = np.ones((3, 3), dtype=np.float64) / 9.0

# 15×15 uniform low-pass
L15 = np.ones((15, 15), dtype=np.float64) / 225.0


# ── Cost computation ──────────────────────────────────────────────────────────

def compute_rho(cover: np.ndarray) -> np.ndarray:
    """
    Compute HILL per-pixel embedding cost.

    Steps:
        r   = |cover * H1|          high-pass residual magnitude
        w   = 1 / (r + eps)         reciprocal (smooth=expensive)
        rho = L15 * (L3 * w)        doubly-smoothed cost

    Clip at 1e12 only to avoid float64 overflow; binary search uses
    lam_lo=1e-12 so the full cost range is handled correctly.
    """
    C   = cover.astype(np.float64)
    eps = 1e-10

    r   = np.abs(convolve(C, H1, mode='mirror'))
    w   = 1.0 / (r + eps)
    s1  = convolve(w,  L3,  mode='mirror')
    rho = convolve(s1, L15, mode='mirror')
    rho = np.minimum(rho, 1e12)

    return rho


# ── Gibbs embedding (shared with S-UNIWARD) ───────────────────────────────────

def find_lambda(rho: np.ndarray, message_length: int,
                lam_lo: float = 1e-12, lam_hi: float = 1e4,
                max_iter: int = 50) -> float:
    """Binary search for Gibbs parameter lambda."""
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
    """Embed random payload via Gibbs model (±1 changes)."""
    flat_rho = rho.flatten()
    lam  = find_lambda(flat_rho, message_length)
    expm = np.exp(-lam * flat_rho)
    beta = expm / (1.0 + expm)

    change    = rng.random(len(flat_rho)) < beta
    direction = rng.integers(0, 2, size=len(flat_rho)) * 2 - 1

    stego_flat = cover.flatten().astype(np.int16)
    stego_flat[change] += direction[change].astype(np.int16)
    stego_flat = np.clip(stego_flat, 0, 255).astype(np.uint8)
    return stego_flat.reshape(cover.shape)


# ── Per-image worker ──────────────────────────────────────────────────────────

def process_image(args):
    cover_path, stego_path, payload_bpp, seed = args
    try:
        cover = np.array(Image.open(cover_path).convert('L'))
        H, W  = cover.shape
        msg_len = int(np.floor(payload_bpp * H * W))

        rho   = compute_rho(cover)
        rng   = np.random.default_rng(seed)
        stego = embed(cover, rho, msg_len, rng)

        Image.fromarray(stego).save(stego_path)
        return cover_path, True, None
    except Exception as e:
        return cover_path, False, str(e)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cover_dir', default='/data/Datasets/Bossbase/boss_256_0.4_suniward/data/real',
                        help='Source cover images (PNG)')
    parser.add_argument('--out_dir',   default='/data/Datasets/Bossbase/boss_256_0.4_hill',
                        help='Output root directory')
    parser.add_argument('--payload',   type=float, default=0.4, help='Bits per pixel')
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

    # Link cover images into real/
    print('\nLinking cover images → data/real/ ...')
    for cf in cover_files:
        dst = real_dir / cf.name
        if not dst.exists():
            shutil.copy2(cf, dst)
    print(f'  {len(cover_files)} cover images ready.')

    # Build task list (skip already-done stego)
    tasks = []
    for i, cf in enumerate(cover_files):
        stem      = cf.stem                          # e.g. "1000"
        stego_out = steg_dir / f'{stem}_stego.png'
        if not stego_out.exists():
            tasks.append((str(cf), str(stego_out), args.payload, args.seed + i))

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
