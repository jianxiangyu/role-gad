import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


class VectorQuantizer(nn.Module):
    def __init__(self, 
                 num_embeddings: int, 
                 embedding_dim: int,
                 commitment_cost: float = 0.25,
                 ema_decay: float = 0.99,
                 dead_code_threshold: int = 2):
        super().__init__()
        
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.ema_decay = ema_decay
        self.dead_code_threshold = dead_code_threshold
        
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
        
        # Always use EMA codebook update
        self.embedding.weight.requires_grad = False
        self.register_buffer('ema_cluster_size', torch.zeros(num_embeddings))
        self.register_buffer('ema_embed_sum', torch.zeros(num_embeddings, embedding_dim))
        self.register_buffer('dead_code_count', torch.zeros(num_embeddings, dtype=torch.long))
        
        self._initialized = False
    
    @torch.no_grad()
    def init_codebook_kmeans(self, data: torch.Tensor, max_iter: int = 10, verbose: bool = True):
        if self._initialized:
            return {'status': 'already_initialized'}
        
        device = self.embedding.weight.device
        data = data.to(device)
        n_samples = data.size(0)
        k = self.num_embeddings
        
        if n_samples >= k:
            indices = torch.randperm(n_samples)[:k]
            centers = data[indices].clone()
        else:
            indices = torch.randint(0, n_samples, (k,))
            centers = data[indices].clone()
        
        chunk_size = 100000  
        
        for it in range(max_iter):
            assignments = torch.empty(n_samples, dtype=torch.long, device=device)
            
            for start in range(0, n_samples, chunk_size):
                end = min(start + chunk_size, n_samples)
                chunk_data = data[start:end]
                distances = 2 - 2 * torch.matmul(chunk_data, centers.t()) 
                assignments[start:end] = torch.argmin(distances, dim=1)
                del distances
            
            new_centers = torch.zeros_like(centers)
            counts = torch.zeros(k, device=device)
            
            for i in range(k):
                mask = assignments == i
                if mask.sum() > 0:
                    new_centers[i] = data[mask].mean(dim=0)
                    counts[i] = mask.sum()
                else:
                    new_centers[i] = data[torch.randint(0, n_samples, (1,))].squeeze()
                    counts[i] = 1
            
            centers = F.normalize(new_centers, p=2, dim=1)
            del new_centers, assignments
        
        self.embedding.weight.data.copy_(centers)
        
        self.ema_embed_sum.data.copy_(centers * counts.unsqueeze(1))
        self.ema_cluster_size.data.copy_(counts)
        self.dead_code_count.zero_()
        
        self._initialized = True
        
        num_used = (counts > 0).sum().item()
        min_count = counts.min().item()
        max_count = counts.max().item()
        mean_count = counts.mean().item()
        std_count = counts.std().item()
        
        probs = counts / counts.sum()
        perplexity = torch.exp(-torch.sum(probs * torch.log(probs + 1e-10))).item()
        
        stats = {
            'num_samples': n_samples,
            'codebook_size': k,
            'num_used': num_used,
            'min_count': int(min_count),
            'max_count': int(max_count),
            'mean_count': mean_count,
            'std_count': std_count,
            'perplexity': perplexity,
            'counts': counts.cpu().numpy()
        }
        
        del centers, counts
        torch.cuda.empty_cache()
        
        return stats
    
    def _reset_dead_codes(self, z: torch.Tensor, encoding_indices: torch.Tensor):
        used_codes = torch.unique(encoding_indices)
        self.dead_code_count += 1
        self.dead_code_count[used_codes] = 0
        
        dead_mask = self.dead_code_count >= self.dead_code_threshold
        num_dead = dead_mask.sum().item()
        
        if num_dead > 0:
            batch_size = z.size(0)
            if batch_size > 0:
                replace_indices = torch.randint(0, batch_size, (num_dead,), device=z.device)
                new_codes = z[replace_indices]
                
                dead_indices = torch.where(dead_mask)[0]
                self.embedding.weight.data[dead_indices] = new_codes
                
                self.ema_cluster_size[dead_indices] = 1.0
                self.ema_embed_sum[dead_indices] = new_codes
                self.dead_code_count[dead_indices] = 0
    
    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        codebook = self.embedding.weight
        
        distances = 2 - 2 * torch.matmul(z, codebook.t())
        
        encoding_indices = torch.argmin(distances, dim=1)  
        z_q = codebook[encoding_indices] 
        
        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(encoding_indices, self.num_embeddings).float()
                cluster_size = one_hot.sum(dim=0)  
                embed_sum = one_hot.t() @ z
                
                self.ema_cluster_size.data.mul_(self.ema_decay).add_(cluster_size, alpha=1 - self.ema_decay)
                self.ema_embed_sum.data.mul_(self.ema_decay).add_(embed_sum, alpha=1 - self.ema_decay)
                
                n = self.ema_cluster_size.sum()
                cluster_size_smoothed = (self.ema_cluster_size + 1e-5) / (n + self.num_embeddings * 1e-5) * n
                
                new_embedding = self.ema_embed_sum / cluster_size_smoothed.unsqueeze(1)
                new_embedding = F.normalize(new_embedding, p=2, dim=1)
                self.embedding.weight.data.copy_(new_embedding)
                
                self._reset_dead_codes(z, encoding_indices)
            
            loss = self.commitment_cost * F.mse_loss(z_q.detach(), z)
        else:
            loss = self.commitment_cost * F.mse_loss(z_q.detach(), z)
        
        z_q = z + (z_q - z).detach()
        
        return z_q, loss, encoding_indices
    
    def get_codebook_usage(self, encoding_indices: torch.Tensor) -> Dict:
        unique, counts = torch.unique(encoding_indices, return_counts=True)
        usage = torch.zeros(self.num_embeddings, device=encoding_indices.device)
        usage[unique] = counts.float()
        
        return {
            'usage': usage,
            'num_used': len(unique),
            'perplexity': torch.exp(-torch.sum(
                (usage / usage.sum()) * torch.log((usage / usage.sum()) + 1e-10)
            ))
        }