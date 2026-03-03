# Role-GAD: Role-Aware Graph Anomaly Detection via Dual-Codebook Vector Quantization

## Requirements

- Python >= 3.8
- PyTorch >= 1.12
- DGL
- scikit-learn
- numpy
- scipy

## Training

```bash
python train.py \
    --dataset tolokers \
    --epochs 500 \
    --lr 0.001 \
    --hidden-dim 64 \
    --latent-dim 128 \
    --num-heads 4 \
    --num-layers 2 \
    --node-codebook-size 64 \
    --edge-codebook-size 64 \
    --recon-weight 0.1 \
    --edge-recon-weight 0.1 \
    --vq-weight 0.5 \
    --dropout 0.3
```