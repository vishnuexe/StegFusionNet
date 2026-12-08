"""
train_srm_branch.py

Adds a parallel LEARNABLE SRM branch to the patch-based model (Mixed2 base:
handcrafted features + 2D mixer) and trains per-dataset on the 7 primary
BossBase datasets.

Branch: raw 32×32 patches → LearnableSRM (30 SRM-init trainable kernels → TLU →
BN → 4×4 pool → 480-d) → concatenated with handcrafted+mixer features → attention.

Protocol: 100 epochs, AdamW, base lr 1e-4, SRM lr 1e-5 (separate param group),
SRM conv frozen for first 5 warmup epochs then unfrozen (protects SRM init).
Per-dataset (never combined). Reports test Acc/F1 + Attention & GradCAM IoU.

Outputs:
  checkpoints/mixed2_srm_<dataset>/best_model.pth
  results/srm_branch/summary.csv
"""

import sys, csv, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from copy import deepcopy
from pathlib import Path
from PIL import Image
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

sys.path.insert(0, str(Path(__file__).parent))
from utils import load_config, set_seed
from dataset import create_dataloaders, SteganalysisDataset
from patch_extractor import PatchExtractor
from feature_extractor import HandcraftedFeatureExtractor
from attention_model import PatchAttentionModel
from train import create_ffn_classifier
from srm_branch import LearnableSRM

DEVICE      = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
BASE_CONFIG = 'config_0.4bpp.yaml'
EPOCHS      = 100
SRM_WARMUP  = 5
SRM_LR      = 1e-5
GRID_SIZE   = 8
PATCH_SIZE  = 32
RESULTS_DIR = Path('results/srm_branch')
CKPT_BASE   = Path('checkpoints')

# Ablation knobs (overridable by drivers)
SRM_TRAINABLE = True            # False => SRM kernels frozen at SRM init (BN still adapts)
SRM_INIT      = 'srm'           # 'srm' or 'random' (random-init trainable conv control)
CKPT_TAG      = 'mixed2_srm'    # checkpoint dir prefix
SUMMARY_NAME  = 'summary.csv'   # output csv name under RESULTS_DIR
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    'suniward_0.4': '/data/Datasets/Bossbase/boss_256_0.4_suniward',
    'suniward_0.1': '/data/Datasets/Bossbase/boss_256_0.1_suniward',
    'hill_0.4':     '/data/Datasets/Bossbase/boss_256_0.4_hill',
    'hill_0.1':     '/data/Datasets/Bossbase/boss_256_0.1_hill',
    'wow_0.4':      '/data/Datasets/Bossbase/boss_256_0.4_wow',
    'wow_0.1':      '/data/Datasets/Bossbase/boss_256_0.1_wow',
    '012':          '/data/Datasets/Bossbase/boss_256_custom012',
}


# ── Model with parallel learnable SRM branch ──────────────────────────────────

class SRMSteganalysisDetector(nn.Module):
    def __init__(self, config, srm_tlu=3.0, srm_pool=4, srm_trainable=True, srm_init='srm'):
        super().__init__()
        self.config = config
        self.num_patches = config['patch']['max_patches']
        self.patch_size  = config['patch']['size']

        self.feature_extractor = HandcraftedFeatureExtractor(config)
        feature_dim   = self.feature_extractor.num_features
        num_raw_maps  = self.feature_extractor.num_feature_maps
        pool_size     = self.feature_extractor._pool_size()
        mixer_cfg     = config['attention'].get('feature_mixer', {})
        num_mixed_2d  = mixer_cfg.get('num_mixed', 16)

        self.srm = LearnableSRM(tlu_threshold=srm_tlu, out_pool=srm_pool,
                                trainable=srm_trainable, init=srm_init)

        self.attention = PatchAttentionModel(
            num_patches=self.num_patches,
            feature_dim=feature_dim,
            embedding_dim=config['attention']['embedding_dim'],
            num_heads=config['attention']['num_heads'],
            num_layers=config['attention']['num_layers'],
            dropout=config['attention']['dropout'],
            num_mixed_features_2d=num_mixed_2d,
            num_raw_maps=num_raw_maps,
            pool_size=pool_size,
            raw_patch_dim=0,
            mixer_version='2.0',
            extra_feature_dim=self.srm.out_dim,
        )
        self.classifier = create_ffn_classifier(
            input_dim=self.attention.output_dim,
            hidden_dims=config['ffn']['hidden_dims'],
            output_dim=config['ffn']['output_dim'],
            dropout=config['ffn']['dropout'],
            leaky_relu=config['ffn']['leaky_relu_negative_slope'],
        )

    def forward(self, feats, raw):
        # feats: [B,P,Dfeat]; raw: [B,P,patch^2] pixel range [0,255]
        B, P, _ = raw.shape
        ps = self.patch_size
        srm_in   = raw.float().view(B * P, 1, ps, ps)
        srm_feat = self.srm(srm_in).view(B, P, -1)
        attended, attn = self.attention(feats, extra=srm_feat)
        logits = self.classifier(attended)
        return logits, attn


# ── Feature precompute (handcrafted+mixer float, raw patches uint8) ───────────

def _patch_extractor(cfg):
    return PatchExtractor(
        patch_size=cfg['patch']['size'], stride=cfg['patch']['stride'],
        max_patches=cfg['patch']['max_patches'],
        random_sampling=cfg['patch']['random_sampling'])

def _extract(model, images, pe):
    bp, _ = pe.extract_patches_batch(images)
    B, N, C, H, W = bp.shape
    pf = bp.view(B * N, C, H, W).to(DEVICE)
    feats = model.feature_extractor.extract_features_batch(pf)
    maps  = model.feature_extractor.extract_feature_maps_pooled_batch(pf).reshape(B * N, -1)
    feats = torch.cat([feats, maps], dim=1)                       # [B*N, Dfeat]
    raw   = ((pf * 0.5 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).view(B * N, -1)
    return feats.view(B, N, -1).cpu(), raw.view(B, N, -1).cpu()

def precompute(loader, model, cfg):
    pe = _patch_extractor(cfg)
    F_all, R_all, L_all = [], [], []
    for images, labels in loader:
        f, r = _extract(model, images, pe)
        F_all.append(f); R_all.append(r); L_all.extend(labels.tolist())
    return TensorDataset(torch.cat(F_all), torch.cat(R_all), torch.tensor(L_all))


# ── Train / eval ──────────────────────────────────────────────────────────────

def run_epoch(model, loader, opt, loss_fn, grad_clip, train):
    model.train() if train else model.eval()
    tot_loss, correct, total = 0.0, 0, 0
    preds_all, labels_all = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for feat, raw, label in loader:
            feat = feat.to(DEVICE); raw = raw.to(DEVICE); label = label.to(DEVICE)
            logits, _ = model(feat, raw)
            loss = loss_fn(logits, label)
            if train:
                opt.zero_grad(); loss.backward()
                if grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
            tot_loss += loss.item()
            preds = logits.argmax(1)
            correct += (preds == label).sum().item(); total += label.size(0)
            preds_all.extend(preds.cpu().numpy()); labels_all.extend(label.cpu().numpy())
    acc = correct / total
    f1  = f1_score(labels_all, preds_all, average='binary', zero_division=0)
    return tot_loss / len(loader), acc, f1


# ── IoU (attention + GradCAM), mirrors compute_iou_mixed2 ─────────────────────

def _iou(pred, gt):
    inter = int((pred & gt).sum()); union = int((pred | gt).sum())
    return inter / union if union > 0 else 0.0

def _extract_one(model, img_t, pe):
    bp, _ = pe.extract_patches_batch(img_t.to(DEVICE))
    B, N, C, H, W = bp.shape
    pf = bp.view(B * N, C, H, W).to(DEVICE)
    feats = model.feature_extractor.extract_features_batch(pf)
    maps  = model.feature_extractor.extract_feature_maps_pooled_batch(pf).reshape(B * N, -1)
    feats = torch.cat([feats, maps], dim=1).view(1, N, -1)
    raw   = ((pf * 0.5 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).view(1, N, -1)
    return feats, raw

def _attn_imp(model, feat, raw):
    model.eval()
    with torch.no_grad():
        _, attn = model(feat, raw)
    imp = attn[0].mean(dim=0).cpu().numpy()
    return (imp - imp.min()) / (imp.max() - imp.min() + 1e-8)

def _gradcam_imp(model, feat, raw):
    model.eval()
    act = {}
    h = model.attention.layers[0].output_proj.register_forward_hook(
        lambda m, i, o: act.__setitem__('A', o))
    model.zero_grad()
    model(feat, raw)
    A = act['A']; h.remove()
    leaf = A.detach().clone().requires_grad_(True)
    logits = model.classifier(leaf.view(leaf.shape[0], -1))
    logits[0, 1].backward()
    imp = torch.relu((leaf.grad * leaf).sum(dim=-1))[0].detach().cpu().numpy()
    model.zero_grad()
    return (imp - imp.min()) / (imp.max() - imp.min() + 1e-8)

def compute_iou(model, cfg, data_dir, mask_dir):
    pe = _patch_extractor(cfg)
    full = SteganalysisDataset(data_dir=str(Path(data_dir) / 'data'),
                               image_size=cfg['dataset']['image_size'],
                               grayscale=cfg['dataset']['grayscale'])
    _, _, test_ds = full.get_splits(
        train_ratio=cfg['data_split']['train_ratio'],
        val_ratio=cfg['data_split']['val_ratio'],
        seed=cfg['seed'],
        train_percentage=cfg['dataset'].get('train_percentage', 100))
    mask_dir = Path(mask_dir)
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
        feat, raw = _extract_one(model, img_t.unsqueeze(0), pe)
        for imp, mk, tk in ((_attn_imp(model, feat, raw), 'am', 'at'),
                            (_gradcam_imp(model, feat, raw), 'gm', 'gt')):
            grid = imp.reshape(GRID_SIZE, GRID_SIZE)
            pmean = (grid >= grid.mean()).astype(np.uint8)
            thr = np.sort(imp)[-k]
            ptopk = (imp >= thr).reshape(GRID_SIZE, GRID_SIZE).astype(np.uint8)
            L[mk].append(_iou(pmean, gt)); L[tk].append(_iou(ptopk, gt))
    f = lambda key: float(np.mean(L[key])) if L[key] else 0.0
    return f('am'), f('at'), f('gm'), f('gt')


# ── Per-dataset run ───────────────────────────────────────────────────────────

def run_dataset(ds_key, ds_root, base_cfg, results):
    print(f'\n{"="*70}\n  {ds_key}\n{"="*70}', flush=True)
    cfg = deepcopy(base_cfg)
    cfg['dataset']['path'] = str(Path(ds_root) / 'data')
    cfg['attention']['feature_mixer']['enabled'] = True
    cfg['attention']['feature_mixer']['version'] = '2.0'
    cfg['features']['use_raw_patches'] = False
    cfg['training']['epochs'] = EPOCHS
    cfg['wandb']['enable'] = False
    set_seed(cfg['seed'])

    ckpt_dir = CKPT_BASE / f'{CKPT_TAG}_{ds_key}'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_l, val_l, test_l = create_dataloaders(cfg)
    model = SRMSteganalysisDetector(cfg, srm_trainable=SRM_TRAINABLE, srm_init=SRM_INIT).to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  params={n_par:,}  SRM out_dim={model.srm.out_dim}', flush=True)

    print('  precomputing features (+ raw patches uint8)...', flush=True)
    t0 = time.time()
    tr_ds = precompute(train_l, model, cfg)
    va_ds = precompute(val_l,   model, cfg)
    te_ds = precompute(test_l,  model, cfg)
    bs = cfg['training']['batch_size']
    tr = DataLoader(tr_ds, batch_size=bs, shuffle=True)
    va = DataLoader(va_ds, batch_size=bs)
    te = DataLoader(te_ds, batch_size=bs)
    print(f'  precompute {time.time()-t0:.0f}s | train {len(tr_ds)} val {len(va_ds)} test {len(te_ds)}', flush=True)

    lr        = float(cfg['training']['learning_rate'])
    wd        = float(cfg['training']['weight_decay'])
    grad_clip = cfg['training'].get('grad_clip_norm', 1.0)
    srm_ids   = {id(p) for p in model.srm.parameters()}
    base_par  = [p for p in model.parameters() if id(p) not in srm_ids]
    opt = optim.AdamW([{'params': base_par, 'lr': lr},
                       {'params': list(model.srm.parameters()), 'lr': SRM_LR}],
                      weight_decay=wd)
    sch = ReduceLROnPlateau(opt, mode='max',
                            patience=cfg['training']['scheduler_params']['patience'],
                            factor=cfg['training']['scheduler_params']['factor'],
                            min_lr=float(cfg['training']['scheduler_params']['min_lr']))
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_state, best_ep = 0.0, None, 0
    model.srm.set_trainable(False)   # warmup: freeze SRM conv
    for ep in range(1, EPOCHS + 1):
        if SRM_TRAINABLE and ep == SRM_WARMUP + 1:
            model.srm.set_trainable(True)
            print(f'  [ep{ep}] SRM conv unfrozen', flush=True)
        _, tr_acc, _ = run_epoch(model, tr, opt, loss_fn, grad_clip, train=True)
        _, va_acc, _ = run_epoch(model, va, None, loss_fn, grad_clip, train=False)
        sch.step(va_acc)
        if va_acc > best_acc:
            best_acc, best_ep = va_acc, ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({'epoch': ep, 'model_state_dict': best_state,
                        'val_acc': best_acc, 'config': cfg}, ckpt_dir / 'best_model.pth')
        if ep % 10 == 0 or ep == 1:
            print(f'  ep{ep:3d}  tr_acc={tr_acc:.4f}  va_acc={va_acc:.4f}  best={best_acc:.4f}', flush=True)

    model.load_state_dict(best_state)
    _, te_acc, te_f1 = run_epoch(model, te, None, loss_fn, grad_clip, train=False)
    print(f'  TEST acc={te_acc:.4f} f1={te_f1:.4f} (best ep {best_ep})', flush=True)

    print('  computing IoU...', flush=True)
    am, at, gm, gt = compute_iou(model, cfg, ds_root, str(Path(ds_root) / 'masks'))
    print(f'  IoU  attn@mean={am:.4f} attn@topK={at:.4f} | gc@mean={gm:.4f} gc@topK={gt:.4f}', flush=True)

    results.append({'dataset': ds_key, 'acc': f'{te_acc:.4f}', 'f1': f'{te_f1:.4f}',
                    'attn_iou_mean': f'{am:.4f}', 'attn_iou_topk': f'{at:.4f}',
                    'gc_iou_mean': f'{gm:.4f}', 'gc_iou_topk': f'{gt:.4f}',
                    'best_epoch': best_ep})
    _write(results)
    del tr_ds, va_ds, te_ds, tr, va, te
    torch.cuda.empty_cache()


def _write(results):
    fields = ['dataset', 'acc', 'f1', 'attn_iou_mean', 'attn_iou_topk',
              'gc_iou_mean', 'gc_iou_topk', 'best_epoch']
    with open(RESULTS_DIR / SUMMARY_NAME, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(results)


def main():
    base_cfg = load_config(BASE_CONFIG)
    print(f'Device {DEVICE} | mixed2 + learnable SRM branch | {EPOCHS} ep', flush=True)
    results = []
    for ds_key, ds_root in DATASETS.items():
        if not Path(ds_root).exists():
            print(f'[SKIP] {ds_key}', flush=True); continue
        run_dataset(ds_key, ds_root, base_cfg, results)
    _write(results)
    print('\n=== SRM-BRANCH SUMMARY ===', flush=True)
    for r in results:
        print(f"{r['dataset']:<14} acc={r['acc']} f1={r['f1']} "
              f"attnIoU={r['attn_iou_mean']} gcIoU={r['gc_iou_mean']}", flush=True)


if __name__ == '__main__':
    main()
