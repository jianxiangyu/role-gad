import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional

from .vqvae import VectorQuantizer
from .gat import ScatterGAT, compute_triplet_weights


class EdgeEncoder(nn.Module):
    def __init__(self, node_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        edge_input_dim = node_dim * 3
        
        self.encoder = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        node_i = x[src]  
        node_j = x[dst] 
        hadamard = node_i * node_j  
        
        edge_feat = torch.cat([node_i, node_j, hadamard], dim=1)
        edge_z = self.encoder(edge_feat)  
        return edge_z


class RoleGAD(nn.Module):
    def __init__(self,
                 node_input_dim: int,
                 hidden_dim: int = 128,
                 latent_dim: int = 64,
                 codebook_size: int = 256,
                 edge_input_dim: int = None,
                 edge_codebook_size: int = 32,
                 gnn_hidden_dim: int = 128,
                 num_classes: int = 2,
                 num_gnn_layers: int = 3,
                 dropout: float = 0.3,
                 commitment_cost: float = 0.25,
                 ema_decay: float = 0.99,
                 dead_code_threshold: int = 2,
                 gnn_num_heads: int = 2,
                 gnn_use_checkpoint: bool = True):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.codebook_size = codebook_size
        self.edge_codebook_size = edge_codebook_size
        self.node_input_dim = node_input_dim
        self.gnn_num_heads = gnn_num_heads
        self.gnn_use_checkpoint = gnn_use_checkpoint
        
        if edge_input_dim is None:
            edge_input_dim = node_input_dim * 3
        self.edge_input_dim = edge_input_dim
        
        self.encoder = nn.Sequential(
            nn.Linear(node_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
        self.vq = VectorQuantizer(codebook_size, latent_dim, commitment_cost,
                                   ema_decay=ema_decay, 
                                   dead_code_threshold=dead_code_threshold)
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)  
        )
        
        self.edge_encoder = EdgeEncoder(node_input_dim, hidden_dim, latent_dim)
        self.edge_vq = VectorQuantizer(edge_codebook_size, latent_dim, commitment_cost,
                                        ema_decay=ema_decay,
                                        dead_code_threshold=dead_code_threshold)
        
        self.edge_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)  
        )
    
        self.register_buffer('extended_edge_index', None)
        self._num_nodes = None
    
        self.scatter_gat = ScatterGAT(
            input_dim=latent_dim,
            hidden_dim=gnn_hidden_dim,
            output_dim=num_classes,
            edge_dim=latent_dim,  
            num_layers=num_gnn_layers,
            num_heads=gnn_num_heads,
            dropout=dropout,
            use_checkpoint=gnn_use_checkpoint,
            node_codebook_size=codebook_size,
            edge_codebook_size=edge_codebook_size
        )
    
    def set_edge_index(self, edge_index: torch.Tensor, num_nodes: int):
        device = edge_index.device
        src, dst = edge_index[0], edge_index[1]
        
        self_loop_idx = torch.arange(num_nodes, device=device)
        all_src = torch.cat([src, self_loop_idx])
        all_dst = torch.cat([dst, self_loop_idx])
        
        extended_edge_index = torch.stack([all_src, all_dst], dim=0)
        
        self.register_buffer('extended_edge_index', extended_edge_index)
        self._num_nodes = num_nodes
        self._num_original_edges = edge_index.size(1)  
    
    def forward(self, 
                x: torch.Tensor, 
                adj: torch.sparse.FloatTensor = None,
                num_nodes: Optional[int] = None) -> Dict[str, torch.Tensor]:
        if num_nodes is None:
            num_nodes = x.size(0)
        
        z_e_raw = self.encoder(x) 
        z_e = F.normalize(z_e_raw, p=2, dim=1)
        z_q, vq_loss, encoding_indices = self.vq(z_e)
        
        z_e_recon = self.decoder(z_q)
        
        base_edge_index = self.extended_edge_index
        
        edge_z_e_raw = self.edge_encoder(x, base_edge_index)  
        edge_z_e = F.normalize(edge_z_e_raw, p=2, dim=1)
        
        edge_z_q, edge_vq_loss, edge_encoding_indices = self.edge_vq(edge_z_e)
        
        num_original = self._num_original_edges
        
        original_edges = base_edge_index[:, :num_original]  
        self_loop_edges = base_edge_index[:, num_original:]
        
        reverse_edges = torch.stack([original_edges[1], original_edges[0]], dim=0) 
        final_edge_index = torch.cat([original_edges, reverse_edges, self_loop_edges], dim=1) 
        
        original_edge_attr = edge_z_q[:num_original]  
        self_loop_attr = edge_z_q[num_original:]
        
        extended_edge_attr = torch.cat([original_edge_attr, original_edge_attr, self_loop_attr], dim=0) 
        
        original_edge_types = edge_encoding_indices[:num_original]
        self_loop_edge_types = edge_encoding_indices[num_original:]  
        extended_edge_types = torch.cat([original_edge_types, original_edge_types, self_loop_edge_types], dim=0)  
        
        node_types = encoding_indices
        edge_types = extended_edge_types
        triplet_weights = compute_triplet_weights(
            node_types=node_types,
            edge_types=edge_types,
            edge_index=final_edge_index,
            node_codebook_size=self.codebook_size,
            edge_codebook_size=self.edge_codebook_size,
            normalize='log_sigmoid',
        )
        self.scatter_gat.set_triplet_weights(triplet_weights)
        
        logits = self.scatter_gat(z_q, final_edge_index, extended_edge_attr, num_nodes, node_types, edge_types)
        
        return {
            'logits': logits,
            'x': x, 
            'z_e': z_e,
            'z_e_raw': z_e_raw,  
            'z_q': z_q,
            'z_e_recon': z_e_recon,  
            'vq_loss': vq_loss,
            'edge_vq_loss': edge_vq_loss,
            'encoding_indices': encoding_indices,
            'edge_encoding_indices': edge_encoding_indices,
            'edge_z_e_raw': edge_z_e_raw,  
            'edge_z_q': edge_z_q if self.extended_edge_index is not None else None,
        }
    
    def compute_loss(self,
                     output: Dict[str, torch.Tensor],
                     x: torch.Tensor,
                     labels: torch.Tensor,
                     train_mask: torch.Tensor,
                     cls_weight: torch.Tensor = None,
                     recon_weight: float = 0.1,
                     vq_weight: float = 0.1,
                     edge_recon_weight: float = 0.1) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = x.device
        
        cls_criterion = nn.CrossEntropyLoss(weight=cls_weight)
        
        cls_loss = cls_criterion(output['logits'][train_mask], labels[train_mask])
        
        recon_loss = F.mse_loss(output['z_e_recon'], output['z_e_raw'])
        
        edge_z_q = output.get('edge_z_q')
        edge_z_e_recon = self.edge_decoder(edge_z_q)
        edge_z_e_raw = output.get('edge_z_e_raw')
        edge_recon_loss = F.mse_loss(edge_z_e_recon, edge_z_e_raw)
    
        vq_loss = output['vq_loss']
        edge_vq_loss = output.get('edge_vq_loss', torch.tensor(0.0, device=device))
        
        total_loss = (cls_loss 
                      + recon_weight * recon_loss 
                      + edge_recon_weight * edge_recon_loss
                      + vq_weight * (vq_loss + edge_vq_loss))
        
        loss_dict = {
            'total': total_loss.item(),
            'cls': cls_loss.item(),
            'recon': recon_loss.item() if isinstance(recon_loss, torch.Tensor) else recon_loss,
            'edge_recon': edge_recon_loss.item() if isinstance(edge_recon_loss, torch.Tensor) else edge_recon_loss,
            'vq': vq_loss.item() if isinstance(vq_loss, torch.Tensor) else vq_loss,
            'edge_vq': edge_vq_loss.item() if isinstance(edge_vq_loss, torch.Tensor) else edge_vq_loss
        }
        
        return total_loss, loss_dict


    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_e_raw = self.encoder(x)
        z_e = F.normalize(z_e_raw, p=2, dim=1) 
        z_q, _, encoding_indices = self.vq(z_e)
        return z_q, encoding_indices
    
    @torch.no_grad()
    def init_codebooks_kmeans(self, x: torch.Tensor, max_iter: int = 10, max_edge_samples: int = None):
        stats = {}
        
        if max_edge_samples is None:
            max_edge_samples = 200000
        
        z_e_raw = self.encoder(x)
        z_e = F.normalize(z_e_raw, p=2, dim=1)
        stats['node'] = self.vq.init_codebook_kmeans(z_e, max_iter=max_iter)
        
        if self.extended_edge_index is not None:
            edge_index = self.extended_edge_index
            num_edges = edge_index.size(1)
            if num_edges > max_edge_samples:
                sample_idx = torch.randperm(num_edges, device=edge_index.device)[:max_edge_samples]
                sampled_edge_index = edge_index[:, sample_idx]
            else:
                sampled_edge_index = edge_index
            
            edge_z_e_raw = self.edge_encoder(x, sampled_edge_index)
            edge_z_e = F.normalize(edge_z_e_raw, p=2, dim=1)
            stats['edge'] = self.edge_vq.init_codebook_kmeans(edge_z_e, max_iter=max_iter)
            stats['edge']['num_samples'] = num_edges 
            stats['edge']['sampled'] = sampled_edge_index.size(1) 
        
        return stats
