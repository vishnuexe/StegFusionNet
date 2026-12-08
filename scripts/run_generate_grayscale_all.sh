#!/bin/bash
# Generate all 12 grayscale stego datasets (6 algos × 2 sources)
# COCO → /data/Datasets/COCO_steg_grayscale/
# Oxford Flower → /data/Datasets/Oxford_steg_grayscale/

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ${CONDA_ENV:-stegfusionnet}
cd "$(dirname "$0")/.."

WORKERS=8

for SOURCE in coco oxflower; do
    for ALGO in suniward hill wow; do
        for PAYLOAD in 0.1 0.4; do
            echo ""
            echo "========================================"
            echo "SOURCE=$SOURCE  ALGO=$ALGO  PAYLOAD=$PAYLOAD"
            echo "========================================"
            python -u generate_steg_grayscale.py \
                --source  $SOURCE \
                --algo    $ALGO \
                --payload $PAYLOAD \
                --workers $WORKERS
        done
    done
done

echo ""
echo "All done."
