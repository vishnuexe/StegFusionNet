"""4-line ablation of the trainable-SRM model (line 4 = learnable 30-kernel SRM
branch, KEPT in every config). Leave-one-out over the 3 non-SRM lines:

  line 1 = 11 handcrafted scalar features   (HandcraftedFeatureExtractor)
  line 2 = feature mixer 2.0 (Conv2d 11->16 over the 11 maps)
  line 3 = raw patch pixels pooled to p x p  (the \\modelB raw mechanism)
  line 4 = learnable SRM branch (480)        -- ALWAYS ON

CONSTRAINT: the mixer is a conv over the handcrafted maps, so it cannot exist
without line 1  =>  use_mixer implies use_hc. Removing line 1 removes the mixer.

Configs (SRM always on):
  full      hc + mixer + raw + SRM
  no_raw    hc + mixer +       SRM   (= current \\modelF)
  no_mixer  hc +         raw + SRM
  no_hc                 raw + SRM   (mixer forced off with hc)

Protocol mirrors run_srmbranch_grayscale.py: spatial_pooling=8, mixer v2.0,
batch 128, COCO 10% subsample, trainable SRM (5-ep warmup then unfrozen),
100 ep standard / 50 ep custom-bitplane. Resumable (skips (dataset,config) rows
already in the summary csv).

Outputs:
  results/ablation_srm/summary.csv
  checkpoints/ablation_srm_<config>_<dataset>/best_model.pth
Launch:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
    nohup python -u run_ablation_srm.py > ablation_srm.log 2>&1 &
"""
import csv, time, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from copy import deepcopy
from pathlib import Path
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
try:
    from sklearn.metrics import f1_score
except Exception:
    def f1_score(y_true, y_pred, average='binary', zero_division=0):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        denom = (2 * tp + fp + fn)
        return float(2 * tp / denom) if denom else float(zero_division)

import train_srm_branch as tsb                      # reuse run_epoch, IoU helpers, consts
from utils import load_config, set_seed
from dataset import create_dataloaders, SteganalysisDataset
from patch_extractor import PatchExtractor
from feature_extractor import HandcraftedFeatureExtractor
from attention_model import PatchAttentionModel
from train import create_ffn_classifier
from srm_branch import LearnableSRM

DEVICE      = tsb.DEVICE
PATCH_SIZE  = tsb.PATCH_SIZE          # 32
GRID_SIZE   = tsb.GRID_SIZE           # 8
SRM_WARMUP  = tsb.SRM_WARMUP          # 5
SRM_LR      = tsb.SRM_LR              # 1e-5
CKPT_BASE   = Path('checkpoints')
RESULTS_DIR = Path('results/ablation_srm')
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Source selection: python run_ablation_srm.py [coco|oxford|boss] ───────────
SOURCE = (sys.argv[1] if len(sys.argv) > 1 else 'coco').lower()

# (dataset_key, root, train_percentage, epochs).  COCO is huge -> 10% subsample;
# Oxford (~8k) / BossBase (~18k) are small -> full dataset (100%).
SOURCES = {
    'coco': [
        ('coco_suniward_0.1', '/data/Datasets/COCO_steg_grayscale/coco_256_0.1_suniward',  10, 100),
        ('coco_suniward_0.4', '/data/Datasets/COCO_steg_grayscale/coco_256_0.4_suniward',  10, 100),
        ('coco_bp012_roi128', '/data/Datasets/COCO_steg_grayscale/coco_256_custom012_4',  100,  50),
        ('coco_bp0_roi128',   '/data/Datasets/COCO_steg_grayscale/coco_256_custom0_4',    100,  50),
        ('coco_lowfreq',      '/data/Datasets/COCO_steg_grayscale/coco_256_lowfreq',      100,  50),
        ('coco_bp0_altline',  '/data/Datasets/COCO_steg_grayscale/coco_256_custom0_4_altline', 100, 50),
        ('coco_bp0_altcol',   '/data/Datasets/COCO_steg_grayscale/coco_256_custom0_4_altcol',  100, 50),
        ('coco_bp0_checker',  '/data/Datasets/COCO_steg_grayscale/coco_256_custom0_4_checker', 100, 50),
        ('coco_bp0_sqcheck',  '/data/Datasets/COCO_steg_grayscale/coco_256_custom0_4_sqcheck', 100, 50),
        ('coco_bp0_rowskip3', '/data/Datasets/COCO_steg_grayscale/coco_256_custom0_4_rowskip3', 100, 50),
        ('coco_bp0_rowskip5', '/data/Datasets/COCO_steg_grayscale/coco_256_custom0_4_rowskip5', 100, 50),
        ('coco_bp012_altline',  '/data/Datasets/COCO_steg_grayscale/coco_256_custom012_4_altline',  100, 50),
        ('coco_bp012_rowskip3', '/data/Datasets/COCO_steg_grayscale/coco_256_custom012_4_rowskip3', 100, 50),
        ('coco_bp012_rowskip5', '/data/Datasets/COCO_steg_grayscale/coco_256_custom012_4_rowskip5', 100, 50),
        ('coco_suniward_lf_0.1', '/data/Datasets/COCO_steg_grayscale/coco_256_0.1_suniward_lowfreq', 100, 100),
    ],
    'oxford': [
        ('oxflower_suniward_0.1', '/data/Datasets/Oxford_steg_grayscale/oxflower_256_0.1_suniward', 100, 100),
        ('oxflower_suniward_0.4', '/data/Datasets/Oxford_steg_grayscale/oxflower_256_0.4_suniward', 100, 100),
        ('oxflower_bp012_roi128', '/data/Datasets/Oxford_steg_grayscale/oxflower_256_custom012_4',  100,  50),
        ('oxflower_bp0_roi128',   '/data/Datasets/Oxford_steg_grayscale/oxflower_256_custom0_4',    100,  50),
        ('oxflower_lowfreq',      '/data/Datasets/Oxford_steg_grayscale/oxflower_256_lowfreq',      100,  50),
    ],
    'boss': [
        ('boss_suniward_0.1', '/data/Datasets/Bossbase/boss_256_0.1_suniward', 100, 100),
        ('boss_suniward_0.4', '/data/Datasets/Bossbase/boss_256_0.4_suniward', 100, 100),
        ('boss_bp012_roi128', '/data/Datasets/Bossbase/boss_256_custom012_4',  100,  50),
        ('boss_bp0_roi128',   '/data/Datasets/Bossbase/boss_256_custom0_4',    100,  50),
        ('boss_lowfreq',      '/data/Datasets/Bossbase/boss_256_lowfreq',      100,  50),
        ('boss_bp012_altline','/data/Datasets/Bossbase/boss_256_custom012_4_altline', 100, 50),
        ('boss_bp012_altcol', '/data/Datasets/Bossbase/boss_256_custom012_4_altcol',  100, 50),
        ('boss_bp012_checker','/data/Datasets/Bossbase/boss_256_custom012_4_checker', 100, 50),
        ('boss_bp012_sqcheck','/data/Datasets/Bossbase/boss_256_custom012_4_sqcheck', 100, 50),
        ('boss_bp012_rowskip3','/data/Datasets/Bossbase/boss_256_custom012_4_rowskip3', 100, 50),
        ('boss_bp012_rowskip5','/data/Datasets/Bossbase/boss_256_custom012_4_rowskip5', 100, 50),
        ('boss_suniward_lf_0.1','/data/Datasets/Bossbase/boss_256_0.1_suniward_lowfreq', 100, 100),
    ],
}
if SOURCE not in SOURCES:
    raise SystemExit(f'unknown source {SOURCE!r}; choose from {list(SOURCES)}')
DATASETS = SOURCES[SOURCE]

# COCO keeps the original filenames (preserve existing 30-cell results); other
# sources get a source suffix so each gets its own summary + table.
_sfx        = '' if SOURCE == 'coco' else f'_{SOURCE}'
SUMMARY     = RESULTS_DIR / f'summary{_sfx}.csv'
TEX         = RESULTS_DIR / f'combined_table{_sfx}.tex'

# ── Ablation configs, named by active components (order: srm,hc,mix,raw). ─────
#    use_mixer implies use_hc. Every config has >=1 active component.
CONFIGS = {
    # ---- SRM ON ----
    'srm+hc+raw':     dict(use_srm=True,  use_hc=True,  use_mixer=False, use_raw=True),
    'srm+raw':        dict(use_srm=True,  use_hc=False, use_mixer=False, use_raw=True),
    'srm':            dict(use_srm=True,  use_hc=False, use_mixer=False, use_raw=False),   # SRM line only
    # ---- SRM OFF ----
    'hc+raw':         dict(use_srm=False, use_hc=True,  use_mixer=False, use_raw=True),
    'raw':            dict(use_srm=False, use_hc=False, use_mixer=False, use_raw=True),
    'hc':             dict(use_srm=False, use_hc=True,  use_mixer=False, use_raw=False),
}
# NOTE: the learned 'mix' (feature-mixer) component is DISABLED per instruction
# (2026-06-23) — do not re-enable until explicitly told. The mixer configs
# (srm+hc+mix+raw, srm+hc+mix, hc+mix+raw, hc+mix) are intentionally removed.

# ── Model: 4-line detector, SRM always on ─────────────────────────────────────
class AblationSRMDetector(nn.Module):
    def __init__(self, config, flags, srm_tlu=3.0, srm_pool=4, srm_trainable=True):
        super().__init__()
        if flags['use_mixer'] and not flags['use_hc']:
            raise ValueError('use_mixer requires use_hc (mixer needs the HC maps)')
        self.flags       = flags
        self.config      = config
        self.num_patches = config['patch']['max_patches']
        self.patch_size  = config['patch']['size']

        self.feature_extractor = HandcraftedFeatureExtractor(config)
        ps           = self.feature_extractor._pool_size()
        num_features = self.feature_extractor.num_features
        num_maps     = self.feature_extractor.num_feature_maps
        num_mixed_2d = config['attention'].get('feature_mixer', {}).get('num_mixed', 16)
        in_chans     = 1 if config['dataset']['grayscale'] else 3

        self.srm = (LearnableSRM(tlu_threshold=srm_tlu, out_pool=srm_pool,
                                 trainable=srm_trainable, init='srm')
                    if flags['use_srm'] else None)

        self.attention = PatchAttentionModel(
            num_patches=self.num_patches,
            feature_dim=(num_features if flags['use_hc'] else 0),
            embedding_dim=config['attention']['embedding_dim'],
            num_heads=config['attention']['num_heads'],
            num_layers=config['attention']['num_layers'],
            dropout=config['attention']['dropout'],
            num_mixed_features_2d=(num_mixed_2d if flags['use_mixer'] else 0),
            num_raw_maps=num_maps,
            pool_size=ps,
            raw_patch_dim=(in_chans * ps * ps if flags['use_raw'] else 0),
            mixer_version='2.0',
            extra_feature_dim=(self.srm.out_dim if self.srm is not None else 0),
        )
        self.classifier = create_ffn_classifier(
            input_dim=self.attention.output_dim,
            hidden_dims=config['ffn']['hidden_dims'],
            output_dim=config['ffn']['output_dim'],
            dropout=config['ffn']['dropout'],
            leaky_relu=config['ffn']['leaky_relu_negative_slope'],
        )

    def forward(self, feats, raw):
        # feats: [B,P,W] (config-dependent layout); raw: [B,P,32*32] in [0,255]
        B, P, _ = raw.shape
        ps = self.patch_size
        if self.srm is not None:
            srm_feat = self.srm(raw.float().view(B * P, 1, ps, ps)).view(B, P, -1)
        else:
            srm_feat = None
        attended, attn = self.attention(feats, extra=srm_feat)
        return self.classifier(attended), attn


# ── Config-aware per-patch feature builder (matches model's expected layout) ──
def _build_feats(model, patches_flat):
    """patches_flat: [M, C, 32, 32] normalized [-1,1] on DEVICE.
    Returns (feats [M, W], raw_full [M, 1024] uint8). Layout:
      [scalar(if use_hc)] [+ maps(if use_mixer)] [+ raw_pooled(if use_raw)]."""
    fe   = model.feature_extractor
    flg  = model.flags
    ps   = fe._pool_size()
    parts = []
    if flg['use_hc']:
        parts.append(fe.extract_features_batch(patches_flat))                 # scalar line
    if flg['use_mixer']:
        maps = fe.extract_feature_maps_pooled_batch(patches_flat).reshape(patches_flat.shape[0], -1)
        parts.append(maps)                                                    # mixer input maps
    if flg['use_raw']:
        raw_pooled = F.adaptive_avg_pool2d(patches_flat.float(), (ps, ps))    # raw line (pooled)
        parts.append(raw_pooled.reshape(patches_flat.shape[0], -1))
    feats = torch.cat(parts, dim=1) if parts else torch.zeros(
        patches_flat.shape[0], 0, device=patches_flat.device)
    raw_full = ((patches_flat * 0.5 + 0.5).clamp(0, 1) * 255).round().to(
        torch.uint8).view(patches_flat.shape[0], -1)                          # SRM branch input
    return feats, raw_full


def _extract(model, images, pe):
    bp, _ = pe.extract_patches_batch(images)
    B, N, Cc, H, W = bp.shape
    pf = bp.view(B * N, Cc, H, W).to(DEVICE)
    feats, raw = _build_feats(model, pf)
    return feats.view(B, N, -1).cpu(), raw.view(B, N, -1).cpu()


def precompute(loader, model, pe):
    Fa, Ra, La = [], [], []
    for images, labels in loader:
        f, r = _extract(model, images, pe)
        Fa.append(f); Ra.append(r); La.extend(labels.tolist())
    return TensorDataset(torch.cat(Fa), torch.cat(Ra), torch.tensor(La))


# ── IoU (config-aware feats; reuses tsb attn/gradcam importance helpers) ──────
def compute_iou(model, cfg, ds_root):
    pe = PatchExtractor(patch_size=cfg['patch']['size'], stride=cfg['patch']['stride'],
                        max_patches=cfg['patch']['max_patches'],
                        random_sampling=cfg['patch']['random_sampling'])
    full = SteganalysisDataset(data_dir=str(Path(ds_root) / 'data'),
                               image_size=cfg['dataset']['image_size'],
                               grayscale=cfg['dataset']['grayscale'])
    _, _, test_ds = full.get_splits(
        train_ratio=cfg['data_split']['train_ratio'], val_ratio=cfg['data_split']['val_ratio'],
        seed=cfg['seed'], train_percentage=cfg['dataset'].get('train_percentage', 100))
    # Standard datasets keep masks at <root>/masks; custom bit-plane datasets
    # keep them at <root>/data/masks. Fall back so IoU works for both.
    mask_dir = Path(ds_root) / 'masks'
    if not mask_dir.exists():
        mask_dir = Path(ds_root) / 'data' / 'masks'
    L = {k: [] for k in ('am', 'at', 'gm', 'gt')}
    for i in range(len(test_ds)):
        img_t, label = test_ds[i]
        if label == 0:
            continue
        stem = Path(test_ds.image_paths[i]).stem.replace('_stego', '')
        mp = mask_dir / f'{stem}_mask.png'
        if not mp.exists():
            continue
        mask = np.array(Image.open(mp).convert('L'), dtype=np.uint8)
        gt = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                gt[r, c] = 1 if mask[r*PATCH_SIZE:(r+1)*PATCH_SIZE,
                                     c*PATCH_SIZE:(c+1)*PATCH_SIZE].any() else 0
        k = int(gt.sum())
        if k == 0:
            continue
        bp, _ = pe.extract_patches_batch(img_t.unsqueeze(0).to(DEVICE))
        B, N, Cc, H, W = bp.shape
        feats, raw = _build_feats(model, bp.view(B * N, Cc, H, W).to(DEVICE))
        feats = feats.view(1, N, -1); raw = raw.view(1, N, -1)
        for imp, mk, tk in ((tsb._attn_imp(model, feats, raw), 'am', 'at'),
                            (tsb._gradcam_imp(model, feats, raw), 'gm', 'gt')):
            grid  = imp.reshape(GRID_SIZE, GRID_SIZE)
            pmean = (grid >= grid.mean()).astype(np.uint8)
            thr   = np.sort(imp)[-k]
            ptopk = (imp >= thr).reshape(GRID_SIZE, GRID_SIZE).astype(np.uint8)
            L[mk].append(tsb._iou(pmean, gt)); L[tk].append(tsb._iou(ptopk, gt))
    f = lambda key: float(np.mean(L[key])) if L[key] else 0.0
    return f('am'), f('at'), f('gm'), f('gt')


# ── One (dataset, config) run ─────────────────────────────────────────────────
def run_one(ds_key, ds_root, cfg_name, flags, base_cfg, pct, epochs, results):
    tag = f'ablation_srm_{cfg_name}_{ds_key}'
    print(f'\n{"="*70}\n  {tag}\n{"="*70}', flush=True)
    cfg = deepcopy(base_cfg)
    cfg['dataset']['path'] = str(Path(ds_root) / 'data')
    cfg['dataset']['train_percentage'] = pct
    cfg['features']['spatial_pooling'] = 8
    cfg['attention'].setdefault('feature_mixer', {})['enabled'] = flags['use_mixer']
    cfg['attention']['feature_mixer']['version'] = '2.0'
    cfg['attention']['feature_mixer']['mixer_pool_size'] = 4
    cfg['training']['batch_size'] = 128
    cfg['wandb']['enable'] = False
    set_seed(cfg['seed'])

    ckpt_dir = CKPT_BASE / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pe = PatchExtractor(patch_size=cfg['patch']['size'], stride=cfg['patch']['stride'],
                        max_patches=cfg['patch']['max_patches'],
                        random_sampling=cfg['patch']['random_sampling'])

    train_l, val_l, test_l = create_dataloaders(cfg)
    model = AblationSRMDetector(cfg, flags, srm_trainable=True).to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    srm_out = model.srm.out_dim if model.srm is not None else 0
    print(f'  flags={flags}  per-patch dim={model.attention.layers[0].input_proj.in_features}'
          f'  params={n_par:,}  SRM out_dim={srm_out}', flush=True)

    t0 = time.time()
    tr = DataLoader(precompute(train_l, model, pe), batch_size=128, shuffle=True)
    va = DataLoader(precompute(val_l,   model, pe), batch_size=128)
    te = DataLoader(precompute(test_l,  model, pe), batch_size=128)
    print(f'  precompute {time.time()-t0:.0f}s', flush=True)

    lr = float(cfg['training']['learning_rate']); wd = float(cfg['training']['weight_decay'])
    grad_clip = cfg['training'].get('grad_clip_norm', 1.0)
    srm_params = list(model.srm.parameters()) if model.srm is not None else []
    srm_ids  = {id(p) for p in srm_params}
    base_par = [p for p in model.parameters() if id(p) not in srm_ids]
    param_groups = [{'params': base_par, 'lr': lr}]
    if srm_params:
        param_groups.append({'params': srm_params, 'lr': SRM_LR})
    opt = optim.AdamW(param_groups, weight_decay=wd)
    sch = ReduceLROnPlateau(opt, mode='max',
                            patience=cfg['training']['scheduler_params']['patience'],
                            factor=cfg['training']['scheduler_params']['factor'],
                            min_lr=float(cfg['training']['scheduler_params']['min_lr']))
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_state, best_ep = 0.0, None, 0
    if model.srm is not None:
        model.srm.set_trainable(False)
    for ep in range(1, epochs + 1):
        if model.srm is not None and ep == SRM_WARMUP + 1:
            model.srm.set_trainable(True); print(f'  [ep{ep}] SRM conv unfrozen', flush=True)
        _, tr_acc, _ = tsb.run_epoch(model, tr, opt, loss_fn, grad_clip, train=True)
        _, va_acc, _ = tsb.run_epoch(model, va, None, loss_fn, grad_clip, train=False)
        sch.step(va_acc)
        if va_acc > best_acc:
            best_acc, best_ep = va_acc, ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({'epoch': ep, 'model_state_dict': best_state, 'val_acc': best_acc,
                        'config': cfg, 'flags': flags}, ckpt_dir / 'best_model.pth')
        if ep % 10 == 0 or ep == 1:
            print(f'  ep{ep:3d}  tr={tr_acc:.4f}  va={va_acc:.4f}  best={best_acc:.4f}', flush=True)

    model.load_state_dict(best_state)
    _, te_acc, te_f1 = tsb.run_epoch(model, te, None, loss_fn, grad_clip, train=False)
    am, at, gm, gt = compute_iou(model, cfg, ds_root)
    print(f'  TEST acc={te_acc:.4f} f1={te_f1:.4f} | gc@mean={gm:.4f} attn@mean={am:.4f} '
          f'(best ep {best_ep})', flush=True)

    results.append({'dataset': ds_key, 'config': cfg_name,
                    'acc': f'{te_acc:.4f}', 'f1': f'{te_f1:.4f}',
                    'attn_iou_mean': f'{am:.4f}', 'attn_iou_topk': f'{at:.4f}',
                    'gc_iou_mean': f'{gm:.4f}', 'gc_iou_topk': f'{gt:.4f}',
                    'best_epoch': best_ep})
    _write(results)
    del tr, va, te


def _write(rows):
    fields = ['dataset', 'config', 'acc', 'f1', 'attn_iou_mean', 'attn_iou_topk',
              'gc_iou_mean', 'gc_iou_topk', 'best_epoch']
    with open(SUMMARY, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    results = []
    if SUMMARY.exists():
        with open(SUMMARY) as f:
            results = list(csv.DictReader(f))
    done = {(r['dataset'], r['config']) for r in results}
    print(f'Device {DEVICE} | SRM ablation | source={SOURCE} | pool=8 batch=128 trainable-SRM '
          f'| out={SUMMARY}', flush=True)
    for ds_key, root, pct, epochs in DATASETS:
        if not Path(root).exists():
            print(f'[SKIP missing] {ds_key} -> {root}', flush=True); continue
        for cfg_name, flags in CONFIGS.items():
            if (ds_key, cfg_name) in done:
                print(f'[SKIP existing] {ds_key} / {cfg_name}', flush=True); continue
            base_cfg = load_config(tsb.BASE_CONFIG)
            run_one(ds_key, root, cfg_name, flags, base_cfg, pct, epochs, results)

    _combined_table(results)


def _combined_table(results):
    """One table: rows = configs (SRM-on block, then SRM-off block), cols = datasets."""
    ds_order  = [d[0] for d in DATASETS]
    cfg_order = list(CONFIGS.keys())
    cell = {(r['dataset'], r['config']): r for r in results}

    # console: acc (gc@mean) per cell
    cw = max(len(c) for c in cfg_order) + 1
    hdr = '  ' + 'config'.ljust(cw) + ''.join(f'{d:>22}' for d in ds_order)
    print('\n=== SRM ABLATION GRID (acc | gc@mean IoU) ===', flush=True)
    print(hdr, flush=True)
    prev_srm = None
    for c in cfg_order:
        srm_on = CONFIGS[c]['use_srm']
        if prev_srm is not None and srm_on != prev_srm:
            print('  ' + '-' * (cw + 22 * len(ds_order)), flush=True)
        prev_srm = srm_on
        row = '  ' + c.ljust(cw)
        for d in ds_order:
            r = cell.get((d, c))
            row += (f"{r['acc']}/{r['gc_iou_mean']}".rjust(22)) if r else '—'.rjust(22)
        print(row, flush=True)

    # LaTeX table for the paper
    tex = TEX
    lines = [r'\begin{tabular}{l' + 'c' * len(ds_order) + '}', r'\toprule',
             'Config & ' + ' & '.join(d.replace('_', r'\_') for d in ds_order) + r' \\',
             r'\midrule']
    prev_srm = None
    for c in cfg_order:
        srm_on = CONFIGS[c]['use_srm']
        if prev_srm is not None and srm_on != prev_srm:
            lines.append(r'\midrule')
        prev_srm = srm_on
        vals = []
        for d in ds_order:
            r = cell.get((d, c))
            vals.append(r['acc'] if r else '--')
        lines.append(c.replace('_', r'\_') + ' & ' + ' & '.join(vals) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    tex.write_text('\n'.join(lines))
    print(f'\nLaTeX table -> {tex}', flush=True)


if __name__ == '__main__':
    main()
