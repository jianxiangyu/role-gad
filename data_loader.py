import numpy as np
import scipy.sparse as sp
import torch
from typing import Dict, Tuple
from sklearn.model_selection import train_test_split
import os
import random

import dgl
from dgl.data import FraudYelpDataset


def set_seed(seed=42):
    """Set random seed"""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def load_dgl_dataset(dataset_name: str = 'yelp', 
                     data_dir: str = None,
                     homo: bool = True, 
                     train_ratio: float = 0.2,
                     val_ratio: float = 0.1,
                     seed: int = 42) -> Dict:
    hetero_graph = None 
    edge_types = []  
    
    if dataset_name == 'yelp':
        dataset = FraudYelpDataset()
        hetero_graph = dataset[0] 
        edge_types = list(hetero_graph.etypes)
        graph = hetero_graph
        if homo:
            graph = dgl.to_homogeneous(dataset[0], ndata=['feature', 'label'])
    else:
        if data_dir is None:
            data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'data')
        
        graph_path = os.path.join(data_dir, dataset_name)
        if not os.path.exists(graph_path):
            raise FileNotFoundError(f"Dataset file not found: {graph_path}")
        
        print(f"  Loading from file: {graph_path}")
        graph = dgl.load_graphs(graph_path)[0][0]
        if hasattr(graph, 'etypes'):
            edge_types = list(graph.etypes)
            hetero_graph = graph
    
    graph.ndata['feature'] = graph.ndata['feature'].float()
    graph.ndata['label'] = graph.ndata['label'].long()
    
    graph = dgl.add_self_loop(graph)
    graph = dgl.to_simple(graph)
    
    labels = graph.ndata['label']
    n = graph.num_nodes()
    
    if 'mark' in graph.ndata:
        index = graph.ndata['mark'].nonzero()[:, 0].numpy().tolist()
    else:
        index = list(range(n))
    
    set_seed(seed)
    idx_train, idx_rest, y_train, y_rest = train_test_split(
        index, labels[index].numpy(), 
        stratify=labels[index].numpy(), 
        train_size=train_ratio, 
        random_state=seed, 
        shuffle=True
    )
    idx_valid, idx_test, y_valid, y_test = train_test_split(
        idx_rest, y_rest, 
        stratify=y_rest, 
        train_size=int(len(index) * val_ratio), 
        random_state=seed, 
        shuffle=True
    )
    
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    
    train_mask[idx_train] = True
    val_mask[idx_valid] = True
    test_mask[idx_test] = True
    
    features = graph.ndata['feature'].numpy()
    labels_np = graph.ndata['label'].numpy()
    num_nodes = n
    
    src, dst = graph.edges()
    
    mask = src < dst
    edge_index_undirected = torch.stack([src[mask], dst[mask]], dim=0)  
    edge_index_full = torch.stack([src, dst], dim=0)  
    
    src_np, dst_np = src.numpy(), dst.numpy()
    adj_homo = sp.csr_matrix(
        (np.ones(len(src_np)), (src_np, dst_np)), 
        shape=(num_nodes, num_nodes)
    )
    
    adj_matrices = {'homo': adj_homo}
    
    return {
        'features': features.astype(np.float32),
        'labels': labels_np.astype(np.int64),
        'adj_matrices': adj_matrices,
        'num_nodes': num_nodes,
        'num_features': features.shape[1],
        'num_classes': len(np.unique(labels_np)),
        'train_mask': train_mask.numpy(),
        'val_mask': val_mask.numpy(),
        'test_mask': test_mask.numpy(),
        'dgl_graph': graph,  
        'edge_index': edge_index_undirected,  
        'edge_index_full': edge_index_full, 
        'edge_types': edge_types,  
    }


def train_val_test_split(num_nodes: int, 
                         labels: np.ndarray,
                         train_ratio: float = 0.02,
                         val_ratio: float = 0.02,
                         test_ratio: float = 0.20,
                         seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    
    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)
    
    for label in np.unique(labels):
        label_indices = np.where(labels == label)[0]
        np.random.shuffle(label_indices)
        
        n = len(label_indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = int(n * test_ratio)
        
        train_mask[label_indices[:n_train]] = True
        val_mask[label_indices[n_train:n_train + n_val]] = True
        test_mask[label_indices[n_train + n_val:n_train + n_val + n_test]] = True
    
    return train_mask, val_mask, test_mask


class GADDataset:
    def __init__(self, data_path: str, 
                 train_ratio: float = 0.20,
                 val_ratio: float = 0.10,
                 test_ratio: float = 0.70,
                 seed: int = 42,
                 device: str = 'cuda',
                 cache_dir: str = None,
                 data_dir: str = None,
                 use_dgl: bool = True,
                 keep_hetero: bool = False):
        self.device = device
        self.data_path = data_path
        self.use_dgl = use_dgl
        self.data_dir = data_dir
        self.keep_hetero = keep_hetero
        
        dataset_name = data_path
        data = load_dgl_dataset(
            dataset_name=dataset_name,
            data_dir=data_dir,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        self.train_mask = data['train_mask']
        self.val_mask = data['val_mask']
        self.test_mask = data['test_mask']
        self.dgl_graph = data.get('dgl_graph', None)
        self._edge_index = data.get('edge_index', None)
        self._edge_index_full = data.get('edge_index_full', None)
        self.hetero_graph = data.get('hetero_graph', None)
        self.edge_types = data.get('edge_types', [])
    
        self.features = data['features']
        self.labels = data['labels']
        self.adj_matrices = data['adj_matrices']
        self.num_nodes = data['num_nodes']
        self.num_features = data['num_features']
        self.num_classes = data['num_classes']
        
        if cache_dir is None:
            if os.path.isfile(data_path):
                cache_dir = os.path.dirname(data_path)
            elif os.path.isdir(data_path):
                cache_dir = data_path
            else:
                cache_dir = os.path.expanduser('~/.cache/yelpchi')
                os.makedirs(cache_dir, exist_ok=True)
        self.cache_dir = cache_dir
        
        self.features_tensor = torch.FloatTensor(self.features).to(device)
        self.labels_tensor = torch.LongTensor(self.labels).to(device)
        self.train_mask_tensor = torch.BoolTensor(self.train_mask).to(device)
        self.val_mask_tensor = torch.BoolTensor(self.val_mask).to(device)
        self.test_mask_tensor = torch.BoolTensor(self.test_mask).to(device)
        
        self.adj_tensors = {}
        for rel, adj in self.adj_matrices.items():
            self.adj_tensors[rel] = self._sparse_to_torch(adj)
        
        self.edge_index = self._edge_index.to(device)
        self.edge_index_full = self._edge_index_full.to(device)
        
    
    def _sparse_to_torch(self, adj: sp.csr_matrix) -> torch.sparse.FloatTensor:
        """Convert sparse matrix to PyTorch sparse tensor"""
        adj_coo = adj.tocoo()
        indices = torch.LongTensor(np.vstack([adj_coo.row, adj_coo.col]))
        values = torch.FloatTensor(adj_coo.data)
        shape = torch.Size(adj_coo.shape)
        return torch.sparse_coo_tensor(indices, values, shape).to(self.device)
    
    def get_normalized_adj(self, relation: str = 'homo') -> torch.sparse.FloatTensor:
        """Get normalized adjacency matrix (for GCN)"""
        adj = self.adj_matrices.get(relation, self.adj_matrices['homo'])
        
        rowsum = np.array(adj.sum(1)).flatten()
        d_inv_sqrt = np.power(rowsum, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        adj_normalized = adj.dot(d_mat_inv_sqrt).T.dot(d_mat_inv_sqrt)
        
        return self._sparse_to_torch(sp.csr_matrix(adj_normalized))
