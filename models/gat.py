import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from torch.utils.checkpoint import checkpoint


class ScatterGraphAttention(nn.Module):
    def __init__(self, 
                 in_features: int, 
                 out_features: int, 
                 edge_dim: int,
                 num_heads: int = 4,
                 concat: bool = True,
                 dropout: float = 0.0,
                 negative_slope: float = 0.2,
                 bias: bool = True,
                 node_codebook_size: int = 256,
                 edge_codebook_size: int = 32):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.edge_dim = edge_dim
        self.num_heads = num_heads
        self.concat = concat
        self.dropout = dropout
        self.negative_slope = negative_slope
        
        self.node_codebook_size = node_codebook_size
        self.edge_codebook_size = edge_codebook_size
        
        self.W = nn.Linear(in_features, out_features * num_heads, bias=False)
        
        self.att_src = nn.Linear(out_features, 1, bias=False)
        self.att_dst = nn.Linear(out_features, 1, bias=False)
        self.att_edge = nn.Linear(edge_dim, num_heads, bias=False)
        
        self.register_buffer(
            'triplet_weights',
            torch.zeros(node_codebook_size, edge_codebook_size, node_codebook_size)
        )
        self.att_triplet = nn.Parameter(torch.tensor(1.0))
        
        self.edge_proj = nn.Linear(edge_dim, out_features, bias=False)
        
        if bias and concat:
            self.bias = nn.Parameter(torch.FloatTensor(out_features * num_heads))
        elif bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.att_src.weight)
        nn.init.xavier_uniform_(self.att_dst.weight)
        nn.init.xavier_uniform_(self.att_edge.weight)
        nn.init.xavier_uniform_(self.edge_proj.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, 
                x: torch.Tensor, 
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                num_nodes: int,
                node_types: Optional[torch.Tensor] = None,
                edge_types: Optional[torch.Tensor] = None) -> torch.Tensor:
        N = num_nodes
        H = self.num_heads
        C = self.out_features
        
        src, dst = edge_index[0], edge_index[1]
        
        h = self.W(x).view(N, H, C) 
        
        alpha_all = self.att_src(h).squeeze(-1)  
        beta_all = self.att_dst(h).squeeze(-1)   
        
        alpha_src = alpha_all[src]  
        alpha_dst = beta_all[dst]  
        
        alpha_edge = self.att_edge(edge_attr) 
        
        src_types = node_types[src] 
        dst_types = node_types[dst] 
        
        stats = self.triplet_weights[src_types, edge_types, dst_types]  
        alpha_triplet = self.att_triplet * stats  
        alpha_triplet = alpha_triplet.unsqueeze(-1) 
        
        alpha = F.leaky_relu(alpha_src + alpha_dst + alpha_edge + alpha_triplet, self.negative_slope) 
        
        del alpha_src, alpha_dst, alpha_edge
        
        alpha = self._softmax_per_node(alpha, dst, num_nodes) 
        
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        h_src = h[src]  

        edge_proj = self.edge_proj(edge_attr) 
        edge_proj = edge_proj.unsqueeze(1)  
        
        msg = (h_src + edge_proj) * alpha.unsqueeze(-1)  
        
        del h_src, edge_proj, alpha
        
        output = torch.zeros(N, H, C, device=x.device, dtype=x.dtype)
        output.scatter_add_(0, dst.view(-1, 1, 1).expand(-1, H, C), msg)
        
        del msg
        
        if self.concat:
            output = output.view(N, H * C)
        else:
            output = output.mean(dim=1) 
        
        if self.bias is not None:
            output = output + self.bias
        
        return output
    
    def _softmax_per_node(self, alpha: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
        H = alpha.size(1)
        alpha_max = torch.full((num_nodes, H), float('-inf'), device=alpha.device, dtype=alpha.dtype)
        alpha_max.scatter_reduce_(0, dst.unsqueeze(-1).expand(-1, H), alpha, reduce='amax', include_self=False)
        alpha = alpha - alpha_max[dst]
        
        del alpha_max
        alpha_exp = torch.exp(alpha)
        
        alpha_sum = torch.zeros(num_nodes, H, device=alpha.device, dtype=alpha.dtype)
        alpha_sum.scatter_add_(0, dst.unsqueeze(-1).expand(-1, H), alpha_exp)
        
        alpha_softmax = alpha_exp / (alpha_sum[dst] + 1e-10)
        
        return alpha_softmax


class ScatterGAT(nn.Module):
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 edge_dim: int,
                 num_layers: int = 2,
                 num_heads: int = 2,
                 dropout: float = 0.3,
                 negative_slope: float = 0.2,
                 use_checkpoint: bool = True,
                 node_codebook_size: int = 256,
                 edge_codebook_size: int = 32):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        self.edge_dim = edge_dim
        self.use_checkpoint = use_checkpoint
        self.node_codebook_size = node_codebook_size
        self.edge_codebook_size = edge_codebook_size
        
        self.layers = nn.ModuleList()
        
        self.layers.append(ScatterGraphAttention(
            input_dim, hidden_dim, edge_dim,
            num_heads=num_heads,
            concat=True,
            dropout=dropout,
            negative_slope=negative_slope,
            node_codebook_size=node_codebook_size,
            edge_codebook_size=edge_codebook_size
        ))
        
        for _ in range(num_layers - 2):
            self.layers.append(ScatterGraphAttention(
                hidden_dim * num_heads, hidden_dim, edge_dim,
                num_heads=num_heads,
                concat=True,
                dropout=dropout,
                negative_slope=negative_slope,
                node_codebook_size=node_codebook_size,
                edge_codebook_size=edge_codebook_size
            ))
        
        if num_layers > 1:
            self.layers.append(ScatterGraphAttention(
                hidden_dim * num_heads, output_dim, edge_dim,
                num_heads=1,
                concat=False,
                dropout=dropout,
                negative_slope=negative_slope,
                node_codebook_size=node_codebook_size,
                edge_codebook_size=edge_codebook_size
            ))
        else:
            self.layers[0] = ScatterGraphAttention(
                input_dim, output_dim, edge_dim,
                num_heads=1,
                concat=False,
                dropout=dropout,
                negative_slope=negative_slope,
                node_codebook_size=node_codebook_size,
                edge_codebook_size=edge_codebook_size
            )
    
    def set_triplet_weights(self, triplet_weights: torch.Tensor):
        for layer in self.layers:
            layer.triplet_weights.copy_(triplet_weights)
    
    def _layer_forward(self, layer, x, edge_index, edge_attr, num_nodes, node_types, edge_types):
        return layer(x, edge_index, edge_attr, num_nodes, node_types, edge_types)
    
    def forward(self, 
                x: torch.Tensor, 
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                num_nodes: int,
                node_types: Optional[torch.Tensor] = None,
                edge_types: Optional[torch.Tensor] = None) -> torch.Tensor:
        for i, layer in enumerate(self.layers[:-1]):
            if self.use_checkpoint and self.training:
                x = checkpoint(self._layer_forward, layer, x, edge_index, edge_attr, num_nodes,
                             node_types, edge_types, use_reentrant=False)
            else:
                x = layer(x, edge_index, edge_attr, num_nodes, node_types, edge_types)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.layers[-1](x, edge_index, edge_attr, num_nodes, node_types, edge_types)
        
        return x


def compute_triplet_weights(node_types: torch.Tensor,
                            edge_types: torch.Tensor,
                            edge_index: torch.Tensor,
                            node_codebook_size: int,
                            edge_codebook_size: int,
                            normalize: str = 'log_sigmoid') -> torch.Tensor:
    device = node_types.device
    
    src, dst = edge_index[0], edge_index[1]
    src_types = node_types[src] 
    dst_types = node_types[dst]  
    
    triplet_counts = torch.zeros(
        node_codebook_size, edge_codebook_size, node_codebook_size,
        device=device, dtype=torch.float
    )
    
    flat_idx = (src_types * edge_codebook_size * node_codebook_size + 
                edge_types * node_codebook_size + 
                dst_types)
    
    ones = torch.ones(flat_idx.size(0), device=device, dtype=torch.float)
    triplet_counts_flat = torch.zeros(
        node_codebook_size * edge_codebook_size * node_codebook_size,
        device=device, dtype=torch.float
    )
    triplet_counts_flat.scatter_add_(0, flat_idx, ones)
    triplet_counts = triplet_counts_flat.view(node_codebook_size, edge_codebook_size, node_codebook_size)
    
    log_counts = torch.log(triplet_counts + 1)
    
    if normalize == 'log':
        triplet_weights = log_counts
        
    elif normalize == 'log_sigmoid':
        mask = triplet_counts > 0
        if mask.sum() > 0:
            log_mean = log_counts[mask].mean()
        else:
            log_mean = 0.0
        triplet_weights = torch.sigmoid((log_counts - log_mean))
        triplet_weights[triplet_counts == 0] = 0.1
    
    return triplet_weights
