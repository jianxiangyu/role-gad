import os
import argparse
from typing import Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score, average_precision_score

from config import Config
from data_loader import GADDataset
from models.joint_model import RoleGAD

def train_joint(
    model: RoleGAD,
    dataset: GADDataset,
    config: Config,
    device: torch.device,
    recon_weight: float = 0.1,
    edge_recon_weight: float = 0.1,
    vq_weight: float = 0.1,
) -> Tuple:
    
    optimizer = AdamW(model.parameters(), lr=config.gnn_lr, weight_decay=config.gnn_weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=50, min_lr=1e-5)
    
    num_class_0 = (dataset.labels_tensor[dataset.train_mask_tensor] == 0).sum().item()
    num_class_1 = (dataset.labels_tensor[dataset.train_mask_tensor] == 1).sum().item()
    cls_weight = torch.FloatTensor([1.0, num_class_0 / num_class_1]).to(device)
    
    adj = dataset.get_normalized_adj('homo')
    
    best_val_auprc = 0
    best_model_state = None
    
    for epoch in range(config.gnn_epochs):
        model.train()
        optimizer.zero_grad()
        
        output = model(
            dataset.features_tensor, adj,
            num_nodes=dataset.num_nodes
        )
        
        total_loss, loss_dict = model.compute_loss(
            output,
            dataset.features_tensor,
            dataset.labels_tensor,
            dataset.train_mask_tensor,
            cls_weight=cls_weight,
            recon_weight=recon_weight,
            vq_weight=vq_weight,
            edge_recon_weight=edge_recon_weight,
        )
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        model.eval()
        with torch.no_grad():
            output = model(
                dataset.features_tensor, adj,
                num_nodes=dataset.num_nodes
            )
            
            val_true = dataset.labels_tensor[dataset.val_mask_tensor].cpu().numpy()
            val_prob = torch.softmax(output['logits'], dim=1)[:, 1][dataset.val_mask_tensor].cpu().numpy()
            val_auroc = roc_auc_score(val_true, val_prob)
            val_auprc = average_precision_score(val_true, val_prob)
            
            scheduler.step(val_auprc)
        
        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:03d} | "
                f"Loss: {loss_dict['total']:.4f} (cls:{loss_dict['cls']:.4f}, "
                f"recon:{loss_dict['recon']:.4f}, vq:{loss_dict['vq']:.4f}, edge_vq:{loss_dict.get('edge_vq', 0):.4f}) | "
                f"AUROC: {val_auroc:.4f} | AUPRC: {val_auprc:.4f} | "
                f"Best AUPRC: {best_val_auprc:.4f}")
        
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\nBest validation AUPRC: {best_val_auprc:.4f}")
    return model


def evaluate(
    model: RoleGAD,
    dataset: GADDataset,
) -> dict:
    adj = dataset.get_normalized_adj('homo')
    
    model.eval()
    with torch.no_grad():
        output = model(
            dataset.features_tensor, adj,
            num_nodes=dataset.num_nodes
        )
        prob = torch.softmax(output['logits'], dim=1)[:, 1]
        y_true = dataset.labels_tensor[dataset.test_mask_tensor].cpu().numpy()
        y_prob = prob[dataset.test_mask_tensor].cpu().numpy()
        auroc = roc_auc_score(y_true, y_prob)
        auprc = average_precision_score(y_true, y_prob)
        
    return {
        'auroc': auroc,
        'auprc': auprc,
    }


def main():
    cfg = Config()
    
    parser = argparse.ArgumentParser(description="Train RoleGAD for fraud detection - Single GPU")
    parser.add_argument('--epochs', type=int, default=cfg.gnn_epochs, help='Training epochs')
    parser.add_argument('--lr', type=float, default=cfg.gnn_lr, help='Learning rate')
    parser.add_argument('--dropout', type=float, default=cfg.gnn_dropout, help='Dropout rate')
    parser.add_argument('--weight-decay', type=float, default=cfg.gnn_weight_decay, help='Weight decay (L2 regularization)')
    parser.add_argument('--hidden-dim', type=int, default=cfg.gnn_hidden_dim, help='GNN hidden dimension')
    parser.add_argument('--vqvae-hidden-dim', type=int, default=cfg.vqvae_hidden_dim, help='VQ-VAE encoder hidden dimension')
    parser.add_argument('--num-layers', type=int, default=cfg.gnn_num_layers, help='Number of GNN layers')
    parser.add_argument('--num-heads', type=int, default=cfg.gnn_num_heads, help='Number of attention heads')
    parser.add_argument('--latent-dim', type=int, default=cfg.vqvae_latent_dim, help='VQ-VAE latent dimension')
    parser.add_argument('--node-codebook-size', type=int, default=cfg.node_codebook_size, help='Node codebook size')
    parser.add_argument('--edge-codebook-size', type=int, default=cfg.edge_codebook_size, help='Edge codebook size')
    parser.add_argument('--recon-weight', type=float, default=cfg.recon_weight, help='Node reconstruction loss weight')
    parser.add_argument('--edge-recon-weight', type=float, default=cfg.edge_recon_weight, help='Edge reconstruction loss weight')
    parser.add_argument('--vq-weight', type=float, default=cfg.vq_weight, help='VQ loss weight')
    parser.add_argument('--commitment-cost', type=float, default=cfg.commitment_cost, help='VQ commitment loss weight')
    
    parser.add_argument('--dataset', type=str, default=cfg.data_path,
                        help='Dataset name: yelp, amazon, elliptic, reddit, tolokers, questions')
    parser.add_argument('--data-dir', type=str, default=cfg.data_dir,
                        help='DGL graph file directory (for elliptic etc datasets)')
    
    parser.add_argument('--seed', type=int, default=cfg.seed, help='Random seed')
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    config = Config()
    config.gnn_epochs = args.epochs
    config.gnn_lr = args.lr
    config.gnn_dropout = args.dropout
    config.gnn_weight_decay = args.weight_decay
    config.gnn_hidden_dim = args.hidden_dim
    config.vqvae_hidden_dim = args.vqvae_hidden_dim
    config.gnn_num_layers = args.num_layers
    config.gnn_num_heads = args.num_heads
    config.vqvae_latent_dim = args.latent_dim
    config.node_codebook_size = args.node_codebook_size
    config.edge_codebook_size = args.edge_codebook_size
    config.recon_weight = args.recon_weight
    config.edge_recon_weight = args.edge_recon_weight
    config.vq_weight = args.vq_weight
    config.commitment_cost = args.commitment_cost
    config.seed = args.seed
    config.data_path = args.dataset
    config.data_dir = args.data_dir

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    print(f"Loading {config.data_path} dataset...")
    dataset = GADDataset(
        config.data_path,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        seed=config.seed,
        device=device,
        data_dir=config.data_dir,
    )
    
    model = RoleGAD(
        node_input_dim=dataset.num_features,
        hidden_dim=config.vqvae_hidden_dim,
        latent_dim=config.vqvae_latent_dim,
        codebook_size=config.node_codebook_size,
        edge_input_dim=dataset.num_features * 3,
        edge_codebook_size=config.edge_codebook_size,
        gnn_hidden_dim=config.gnn_hidden_dim,
        num_classes=dataset.num_classes,
        num_gnn_layers=config.gnn_num_layers,
        dropout=config.gnn_dropout,
        commitment_cost=config.commitment_cost,
        ema_decay=config.ema_decay,
        dead_code_threshold=config.dead_code_threshold,
        gnn_num_heads=config.gnn_num_heads,
    ).to(device)
    
    edge_index = dataset.edge_index
    model.set_edge_index(edge_index, dataset.num_nodes)
    
    init_stats = model.init_codebooks_kmeans(dataset.features_tensor, max_iter=10, max_edge_samples=config.max_edge_samples)
    
    model = train_joint(
        model, dataset, config, device,
        recon_weight=args.recon_weight,
        edge_recon_weight=args.edge_recon_weight,
        vq_weight=args.vq_weight,
    )
    
    results = evaluate(model, dataset)
    
    print(f"\nFINAL_AUROC={results['auroc']:.4f}", flush=True)
    print(f"FINAL_AUPRC={results['auprc']:.4f}", flush=True)

    os._exit(0)

if __name__ == '__main__':
    main()
