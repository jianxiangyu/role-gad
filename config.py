from dataclasses import dataclass

@dataclass
class Config:
    data_path: str = 'yelp' 
    data_dir: str = './data'  
    
    train_ratio: float = 0.20
    val_ratio: float = 0.10
    test_ratio: float = 0.70
    seed: int = 42
    
    vqvae_hidden_dim: int = 64      
    vqvae_latent_dim: int = 64      
    node_codebook_size: int = 256   
    edge_codebook_size: int = 16   
    max_edge_samples: int = 1000000
    commitment_cost: float = 0.7
    ema_decay: float = 0.99        
    dead_code_threshold: int = 2   
    
    recon_weight: float = 0.4      
    edge_recon_weight: float = 0.4  
    vq_weight: float = 0.5         
    
    gnn_hidden_dim: int = 64    
    gnn_num_layers: int = 3
    gnn_dropout: float = 0.3
    gnn_epochs: int = 300
    gnn_lr: float = 0.001
    gnn_weight_decay: float = 0.0001
    gnn_num_heads: int = 4
    
    device: str = 'cuda'


config = Config()