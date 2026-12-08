"""
prepare_cover_coco.py

Resize all COCO train2017 images to 256x256 RGB PNG and copy to the shared
cover directory for colour stego generation.

Source : /data/Datasets/COCO/train2017/   (118,287 JPEGs)
Output : /data/Datasets/COCO_steg/cover/  (N RGB PNGs, original filename stem)

Usage:
    python prepare_cover_coco.py [--workers 8]
"""

import argparse
import time
from pathlib import Path
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed


SRC_DIR = Path('/data/Datasets/COCO/train2017')
DST_DIR = Path('/data/Datasets/COCO_steg/cover')


def process_one(args):
    src, dst = args
    try:
        img = Image.open(src).convert('RGB')
        img = img.resize((256, 256), Image.BILINEAR)
        img.save(dst, format='PNG')
        return src, True, None
    except Exception as e:
        return src, False, str(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    DST_DIR.mkdir(parents=True, exist_ok=True)

    src_files = sorted(SRC_DIR.glob('*.jpg')) + sorted(SRC_DIR.glob('*.jpeg'))
    print(f'Source : {SRC_DIR}  ({len(src_files)} images)')
    print(f'Output : {DST_DIR}')

    tasks = []
    for sf in src_files:
        dst = DST_DIR / (sf.stem + '.png')
        if not dst.exists():
            tasks.append((str(sf), str(dst)))

    if not tasks:
        print('All cover images already exist. Nothing to do.')
        return

    print(f'Preparing {len(tasks)} images ({len(src_files)-len(tasks)} already done) '
          f'with {args.workers} workers ...')
    t0 = time.time()
    done = errors = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_one, t): t for t in tasks}
        for fut in as_completed(futures):
            _, ok, err = fut.result()
            done += 1
            if not ok:
                errors += 1
                print(f'  ERROR: {err}')
            if done % 5000 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                rate = done / elapsed
                rem = (len(tasks) - done) / rate if rate > 0 else 0
                print(f'  {done}/{len(tasks)}  ({rate:.1f} img/s, ~{rem:.0f}s remaining)')

    elapsed = time.time() - t0
    print(f'\nDone. {done-errors}/{done} successful in {elapsed:.0f}s')
    print(f'Cover images: {len(list(DST_DIR.glob("*.png")))}')


if __name__ == '__main__':
    main()
