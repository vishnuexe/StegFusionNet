"""
run_ablation_hcfeat.py

Hand-crafted (HC) feature-group ablation inside the full StegFusionNet
(SRM + HC + Raw). Leave-one-group-out: for each of the 8 HC feature groups,
retrain the full model with that group's columns removed from the HC
descriptor. 'full' (nothing removed) is re-run in the same script as the
reference so every number comes from an identical pipeline (seed 42).

Datasets: BOSS 0.1 bpp and COCO 0.4 bpp for S-UNIWARD / HILL / WOW -- the
settings where the full model is well off both ceiling and chance.

Writes results/ablation_hcfeat/summary.csv (resumable).
Usage: python run_ablation_hcfeat.py
"""
import sys
sys.argv = ['run_ablation_hcfeat.py', 'boss']   # SOURCE arg for run_ablation_srm import

import csv
import shutil
from pathlib import Path

import torch

import run_ablation_srm as R
import train_srm_branch as tsb
from feature_extractor import HandcraftedFeatureExtractor
from utils import load_config

# Feature order produced by HandcraftedFeatureExtractor.extract_features_batch
# (grayscale, use_srm/cooccurrence off): each map contributes `agg` columns.
MAP_ORDER = ['fft', 'grad_x', 'grad_y', 'min_filter', 'max_filter',
             'diff_h', 'diff_v', 'laplacian', 'noise_resid', 'haar_hh', 'low_pass']
GROUPS = {
    'full':       [],
    'no_fft':     ['fft'],
    'no_grad':    ['grad_x', 'grad_y'],
    'no_minmax':  ['min_filter', 'max_filter'],
    'no_diff':    ['diff_h', 'diff_v'],
    'no_lap':     ['laplacian'],
    'no_noise':   ['noise_resid'],
    'no_haar':    ['haar_hh'],
    'no_lowpass': ['low_pass'],
}

_DROP = []   # set per run before the model is built


class MaskedHCExtractor(HandcraftedFeatureExtractor):
    """HC extractor with the maps in _DROP removed from the scalar descriptor."""

    def __init__(self, config):
        super().__init__(config)
        assert self.feature_names == MAP_ORDER, self.feature_names
        agg = self.num_features // len(MAP_ORDER)
        assert agg * len(MAP_ORDER) == self.num_features
        keep = [i for i, n in enumerate(MAP_ORDER) if n not in _DROP]
        self._keep_idx = torch.cat([torch.arange(i * agg, (i + 1) * agg) for i in keep])
        self.num_features = len(self._keep_idx)

    def extract_features_batch(self, patches):
        f = super().extract_features_batch(patches)
        return f[:, self._keep_idx.to(f.device)]


R.HandcraftedFeatureExtractor = MaskedHCExtractor   # AblationSRMDetector picks this up

FULL_FLAGS = dict(use_srm=True, use_hc=True, use_mixer=False, use_raw=True)
DATASETS = [
    ('boss_suniward_0.1', '/data/Datasets/Bossbase/boss_256_0.1_suniward',  100, 100),
    ('boss_hill_0.1',     '/data/Datasets/Bossbase/boss_256_0.1_hill',      100, 100),
    ('boss_wow_0.1',      '/data/Datasets/Bossbase/boss_256_0.1_wow',       100, 100),
    ('coco_suniward_0.4', '/data/Datasets/COCO_steg_grayscale/coco_256_0.4_suniward', 10, 100),
    ('coco_hill_0.4',     '/data/Datasets/COCO_steg_grayscale/coco_256_0.4_hill',     10, 100),
    ('coco_wow_0.4',      '/data/Datasets/COCO_steg_grayscale/coco_256_0.4_wow',      10, 100),
    # extension: remaining payload per source (BOSS 0.4, COCO 0.1)
    ('boss_suniward_0.4', '/data/Datasets/Bossbase/boss_256_0.4_suniward',  100, 100),
    ('boss_hill_0.4',     '/data/Datasets/Bossbase/boss_256_0.4_hill',      100, 100),
    ('boss_wow_0.4',      '/data/Datasets/Bossbase/boss_256_0.4_wow',       100, 100),
    ('coco_suniward_0.1', '/data/Datasets/COCO_steg_grayscale/coco_256_0.1_suniward', 10, 100),
    ('coco_hill_0.1',     '/data/Datasets/COCO_steg_grayscale/coco_256_0.1_hill',     10, 100),
    ('coco_wow_0.1',      '/data/Datasets/COCO_steg_grayscale/coco_256_0.1_wow',      10, 100),
]

OUT = Path('results/ablation_hcfeat'); OUT.mkdir(parents=True, exist_ok=True)
R.SUMMARY = OUT / 'summary.csv'
results = list(csv.DictReader(open(R.SUMMARY))) if R.SUMMARY.exists() else []
done = {(r['dataset'], r['config']) for r in results}
print(f'[hcfeat] start, {len(results)} existing', flush=True)

for ds_key, root, pct, epochs in DATASETS:
    if not Path(root).exists():
        print(f'[MISS root] {root}', flush=True); continue
    for gname, drop in GROUPS.items():
        if (ds_key, gname) in done:
            continue
        _DROP[:] = drop
        base = load_config(tsb.BASE_CONFIG)
        R.run_one(ds_key, root, f'hcfeat_{gname}', FULL_FLAGS, base, pct, epochs, results)
        results[-1]['config'] = gname          # store short name
        R._write(results)
        shutil.rmtree(Path('checkpoints') / f'ablation_srm_hcfeat_{gname}_{ds_key}',
                      ignore_errors=True)
        torch.cuda.empty_cache()

print('[hcfeat] ALL DONE', flush=True)
