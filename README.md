# StegFusionNet

StegFusionNet is a patch-based steganalysis model that both detects and localises spatial-domain embedding (S-UNIWARD, HILL, WOW) in grayscale images. Each 256×256 image is split into an 8×8 grid of 32×32 patches. Every patch is described by three fused streams:

1. **Learnable SRM branch**: 30 SRM high-pass kernels initialised from `SRM_Kernels.npy`, followed by TLU → BatchNorm → 4×4 pooling (480-d).
2. **Hand-crafted (HC) features**: 11 residual / frequency maps (FFT, gradients, min/max filters, first-order differences, Laplacian, noise residual, Haar HH, low-pass), each pooled to 8×8 (704-d).
3. **Raw patch stream**: pooled patch pixels.

Patch self-attention runs over the 64 patch tokens, and an FFN classifier gives the cover/stego decision. Localisation maps come from Grad-CAM at the first attention layer's output projection and are scored with IoU against the ground-truth 8×8 embedding grid.

## Layout

| File | Purpose |
|---|---|
| `srm_branch.py` | Learnable SRM branch |
| `feature_extractor.py` | Hand-crafted feature extractor (11 maps) |
| `patch_extractor.py`, `dataset.py`, `utils.py` | Patch grid, data loading (class-stratified 70/15/15 split, seed 42), helpers |
| `attention_model.py` | Patch self-attention + classifier |
| `train.py` | Base training loop |
| `train_srm_branch.py` | Training / evaluation of the full model, including Grad-CAM IoU |
| `run_ablation_srm.py` | Stream ablation (SRM / HC / raw) |
| `run_ablation_hcfeat.py` | Leave-one-group-out ablation of the HC feature groups |
| `gen_hcfeat_table.py` | Builds the HC-ablation LaTeX table from `results/ablation_hcfeat/summary.csv` |
| `prepare_cover_coco.py`, `generate_steg_grayscale.py`, `generate_{suniward,hill,wow}.py` | Cover preparation and stego generation (simulated ±1 embedding) with per-pixel modification masks |
| `config_0.4bpp.yaml` | Base configuration |
| `scripts/` | Launch scripts |

## Setup

```bash
conda create -n stegfusionnet python=3.13 -y
conda activate stegfusionnet
pip install -r requirements.txt
```

## Data

Each dataset directory is expected to look like this:

```
<dataset_root>/
    data/real/   cover PNGs (256×256 grayscale)
    data/steg/   stego PNGs
    masks/       binary modification masks (used for IoU)
```

* **BOSSbase 1.01**: resize the covers to 256×256 grayscale, then generate the stego images with the generators in this repo.
* **COCO**: run `python prepare_cover_coco.py`, then `python generate_steg_grayscale.py --source coco --algo {suniward,hill,wow} --payload {0.1,0.4}`. `scripts/run_generate_grayscale_all.sh` does this for every combination.

Dataset roots are hard-coded near the top of `train_srm_branch.py`, `run_ablation_srm.py` and `run_ablation_hcfeat.py` (e.g. `/data/Datasets/Bossbase/boss_256_0.1_suniward`). Edit them to point at your own copies.

## Running

```bash
# Full model on the BOSSbase settings
python -u train_srm_branch.py

# Stream ablation (source: boss | coco | oxford)
python -u run_ablation_srm.py boss

# HC feature-group ablation (12 settings x 9 variants; resumable)
python -u run_ablation_hcfeat.py
python gen_hcfeat_table.py
```

Results are written to `results/` and checkpoints to `checkpoints/`.

## Notes

* Training and evaluation are always done per dataset; datasets are never pooled.
* `SRM_Kernels.npy` contains the standard 30 SRM high-pass filters.
