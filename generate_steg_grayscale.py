"""
generate_steg_grayscale.py

Generate grayscale steganographic datasets from COCO or Oxford Flower images.

Steps per image:
  1. Load source JPEG → convert to grayscale ('L') → resize to 256×256
  2. Save grayscale cover PNG to shared cover dir (skips if already exists)
  3. Embed payload via chosen algorithm (S-UNIWARD / HILL / WOW)
  4. Save stego PNG and binary mask PNG to output dataset dir

Output layout:
  <out_root>/<prefix>_256_<payload>_<algo>/
      data/real/    ← symlink to shared grayscale cover dir
      data/steg/    ← <stem>_stego.png
      masks/        ← <stem>_mask.png

Usage:
    python generate_steg_grayscale.py \\
        --source  coco           \\   # or oxflower
        --algo    suniward       \\   # suniward | hill | wow
        --payload 0.4            \\
        --workers 8
"""

import argparse, os, time
import numpy as np
from pathlib import Path
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── Source / output roots ─────────────────────────────────────────────────────

COCO_RAW_DIR   = Path('/data/Datasets/COCO/train2017')
OXF_RAW_ROOT   = Path('/data/Datasets/Oxford_flower/dataset')
COCO_COVER_DIR = Path('/data/Datasets/COCO_steg_grayscale/cover')
OXF_COVER_DIR  = Path('/data/Datasets/Oxford_steg_grayscale/cover')
COCO_OUT_ROOT  = Path('/data/Datasets/COCO_steg_grayscale')
OXF_OUT_ROOT   = Path('/data/Datasets/Oxford_steg_grayscale')

IMG_SIZE = 256


# ── Algorithm imports (lazy, resolved at worker spawn) ────────────────────────

def _get_algo_module(algo):
    import importlib, sys
    sys.path.insert(0, str(Path(__file__).parent))
    mod_name = {'suniward': 'generate_suniward',
                'hill':     'generate_hill',
                'wow':      'generate_wow'}[algo]
    return importlib.import_module(mod_name)


# ── Worker ────────────────────────────────────────────────────────────────────

def process_image(args):
    src_path, cover_path, stego_path, mask_path, payload_bpp, seed, algo = args
    try:
        # Load + convert to grayscale 256×256
        img_gray = np.array(
            Image.open(src_path).convert('L').resize(
                (IMG_SIZE, IMG_SIZE), Image.BILINEAR),
            dtype=np.uint8)

        # Save grayscale cover (only if not already done by another dataset)
        if not Path(cover_path).exists():
            Image.fromarray(img_gray).save(cover_path)

        # Already stego'd?
        if Path(stego_path).exists() and Path(mask_path).exists():
            return src_path, True, None

        # Embed
        m = _get_algo_module(algo)
        msg_len = int(np.floor(payload_bpp * IMG_SIZE * IMG_SIZE))
        rho = m.compute_rho(img_gray)
        rng = np.random.default_rng(seed)
        stego = m.embed(img_gray, rho, msg_len, rng)
        mask  = (stego != img_gray).astype(np.uint8) * 255

        Image.fromarray(stego).save(stego_path)
        Image.fromarray(mask).save(mask_path)
        return src_path, True, None
    except Exception as e:
        return src_path, False, str(e)


# ── Source image discovery ────────────────────────────────────────────────────

def collect_coco_images():
    """Return list of (stem, src_path) for all COCO train2017 JPEGs."""
    paths = sorted(COCO_RAW_DIR.glob('*.jpg'))
    return [(p.stem, p) for p in paths]


def collect_oxflower_images():
    """Return list of (stem, src_path) walking all class subdirs."""
    paths = sorted(OXF_RAW_ROOT.rglob('*.jpg'))
    return [(p.stem, p) for p in paths]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',  required=True, choices=['coco', 'oxflower'])
    parser.add_argument('--algo',    required=True, choices=['suniward', 'hill', 'wow'])
    parser.add_argument('--payload', type=float, required=True)
    parser.add_argument('--workers', type=int,   default=8)
    parser.add_argument('--seed',    type=int,   default=42)
    args = parser.parse_args()

    # Resolve paths
    if args.source == 'coco':
        cover_dir = COCO_COVER_DIR
        out_root  = COCO_OUT_ROOT
        prefix    = 'coco'
        images    = collect_coco_images()
    else:
        cover_dir = OXF_COVER_DIR
        out_root  = OXF_OUT_ROOT
        prefix    = 'oxflower'
        images    = collect_oxflower_images()

    payload_str = str(args.payload).rstrip('0').rstrip('.')
    ds_name  = f'{prefix}_256_{payload_str}_{args.algo}'
    out_dir  = out_root / ds_name
    steg_dir = out_dir / 'data' / 'steg'
    mask_dir = out_dir / 'masks'
    real_dir = out_dir / 'data' / 'real'

    cover_dir.mkdir(parents=True, exist_ok=True)
    steg_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # data/real → symlink to shared grayscale cover dir
    if not real_dir.exists() and not real_dir.is_symlink():
        real_dir.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(cover_dir.resolve(), real_dir)

    print(f'Source      : {args.source}  ({len(images)} images)')
    print(f'Algorithm   : {args.algo}  payload={args.payload} bpp')
    print(f'Cover dir   : {cover_dir}')
    print(f'Output      : {out_dir}')
    print(f'Workers     : {args.workers}')

    tasks = []
    for i, (stem, src) in enumerate(images):
        cover_out = cover_dir / f'{stem}.png'
        stego_out = steg_dir  / f'{stem}_stego.png'
        mask_out  = mask_dir  / f'{stem}_mask.png'
        if not stego_out.exists():
            tasks.append((str(src), str(cover_out), str(stego_out),
                          str(mask_out), args.payload, args.seed + i, args.algo))

    if not tasks:
        print('\nAll stego images already exist. Nothing to do.')
        return

    print(f'\nEmbedding {len(tasks)} images '
          f'({len(images) - len(tasks)} already done) ...')
    t0 = time.time()
    done = errors = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_image, t): t for t in tasks}
        for fut in as_completed(futures):
            _, ok, err = fut.result()
            done += 1
            if not ok:
                errors += 1
            if done % 5000 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 1
                rem  = (len(tasks) - done) / rate
                print(f'  {done}/{len(tasks)}  ({rate:.1f} img/s, ~{rem:.0f}s remaining)')

    print(f'\nDone. {done - errors}/{done} successful in {time.time() - t0:.0f}s')
    print(f'  data/steg/ : {len(list(steg_dir.glob("*.png")))}')
    print(f'  masks/     : {len(list(mask_dir.glob("*.png")))}')
    print(f'  cover/     : {len(list(cover_dir.glob("*.png")))}')


if __name__ == '__main__':
    main()
