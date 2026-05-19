import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import javalang
import numpy as np
from collections import defaultdict

class GraphBertEncoder(nn.Module):
    """Graph-BERT编码器，用于处理AST图结构"""
    
    def __init__(self, 
                 input_dim=66,
                 hidden_dim=128, 
                 output_dim=768, 
                 num_layers=6, 
                 num_heads=8, 
                 dropout=0.1,
                 max_nodes=400,
                 max_degree=10):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_nodes = max_nodes
        self.max_degree = max_degree
        
        # 节点特征投影
        self.node_projection = nn.Linear(input_dim, hidden_dim)
        
        # 位置编码
        self.pos_encoding = nn.Parameter(torch.randn(max_nodes, hidden_dim))
        
        # Graph-BERT层
        self.layers = nn.ModuleList([
            GraphBertLayer(hidden_dim, num_heads, dropout) 
            for _ in range(num_layers)
        ])
        
        # 输出投影
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        
        # 全局池化后的MLP
        self.mlp = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim)
        )
        
    def forward(self, node_features, adj_matrix, mask=None):
        """
        Args:
            node_features: [batch_size, max_nodes, input_dim]
            adj_matrix: [batch_size, max_nodes, max_nodes]
            mask: [batch_size, max_nodes] - 1表示真实节点，0表示填充节点
        """
        batch_size, max_nodes, _ = node_features.shape
        
        # 节点特征投影
        x = self.node_projection(node_features)  # [batch_size, max_nodes, hidden_dim]
        
        # 添加位置编码
        x = x + self.pos_encoding[:max_nodes].unsqueeze(0)
        
        # 创建注意力掩码
        if mask is not None:
            attention_mask = mask.unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, max_nodes]
            attention_mask = attention_mask.expand(-1, self.num_heads, max_nodes, -1)
        else:
            attention_mask = None
        
        # 通过Graph-BERT层
        for layer in self.layers:
            x = layer(x, adj_matrix, attention_mask)
        
        # 输出投影
        x = self.output_projection(x)  # [batch_size, max_nodes, output_dim]
        
        # 全局平均池化（只对真实节点）
        if mask is not None:
            # 创建mask用于池化
            pool_mask = mask.unsqueeze(-1).float()  # [batch_size, max_nodes, 1]
            x = (x * pool_mask).sum(dim=1) / (pool_mask.sum(dim=1) + 1e-8)
        else:
            x = x.mean(dim=1)
        
        # MLP处理
        x = self.mlp(x)
        
        return x

class GraphBertLayer(nn.Module):
    """Graph-BERT层"""
    
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # 多头自注意力
        self.self_attention = MultiHeadAttention(hidden_dim, num_heads, dropout)
        
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, adj_matrix, attention_mask=None):
        """
        Args:
            x: [batch_size, max_nodes, hidden_dim]
            adj_matrix: [batch_size, max_nodes, max_nodes]
            attention_mask: [batch_size, num_heads, max_nodes, max_nodes]
        """
        # 自注意力
        attn_output = self.self_attention(x, x, x, attention_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x

class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # 线性变换
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, attention_mask=None):
        batch_size = query.size(0)
        
        # 线性变换并重塑
        query = self.query_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.key_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        value = self.value_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力分数
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # 应用注意力掩码
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, -1e9)
        
        # Softmax
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重
        context = torch.matmul(attention_weights, value)
        
        # 重塑并投影
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.hidden_dim)
        output = self.output_proj(context)
        
        return output

class ASTToGraphBert:
    """将AST转换为Graph-BERT输入格式，节点类型用embedding，属性(name/value)用hash embedding拼接"""
    def __init__(self, max_nodes=400, max_degree=10, feature_dim=50, attr_dim=16, type_vocab=None, attr_bucket_size=1000):
        self.max_nodes = max_nodes
        self.max_degree = max_degree
        self.feature_dim = feature_dim  # 类型嵌入维度
        self.attr_dim = attr_dim
        # 拼接后节点向量总维度（勿与 feature_dim 混用；原先误用 feature_dim 对齐会把属性维整段截掉）
        self.node_feature_dim = feature_dim + attr_dim
        self.type_vocab = type_vocab or {}
        self.type_list = []
        self.type_embedding = None
        self.attr_bucket_size = attr_bucket_size
        self.attr_embedding = nn.Embedding(self.attr_bucket_size, self.attr_dim)
        self._init_type_embedding()

    def _hash_attr(self, s):
        # 简单hash到bucket
        if not s or not isinstance(s, str):
            return 0
        return abs(hash(s)) % self.attr_bucket_size

    def ast_to_graphbert_input(self, code):
        """将代码转换为Graph-BERT输入，节点类型+属性embedding拼接"""
        try:
            tree = javalang.parse.parse(code)
            nodes = []
            edges = []
            node_types = []
            attr_ids = []
            for path, node in tree:
                node_id = len(nodes)
                nodes.append(node_id)
                node_type = type(node).__name__
                node_types.append(node_type)
                # 提取属性（优先name，其次value）
                attr_val = None
                if hasattr(node, 'name') and node.name:
                    attr_val = str(node.name)
                elif hasattr(node, 'value') and node.value:
                    attr_val = str(node.value)
                attr_ids.append(self._hash_attr(attr_val))
                if len(path) > 0:
                    parent_id = nodes.index(path[-1]) if path[-1] in nodes else node_id - 1
                    edges.append((parent_id, node_id))
            if len(nodes) == 0:
                return self._create_empty_input()
            n_nodes = len(nodes)
            adj_matrix = np.zeros((n_nodes, n_nodes))
            for edge in edges:
                adj_matrix[edge[0], edge[1]] = 1
                adj_matrix[edge[1], edge[0]] = 1
            # 类型embedding索引
            type_ids = np.zeros(n_nodes, dtype=np.int64)
            for i, node_type in enumerate(node_types):
                type_ids[i] = self.type_vocab.get(node_type, self.type_vocab.get('Unknown', 0))
            type_ids_tensor = torch.tensor(type_ids)
            attr_ids_tensor = torch.tensor(attr_ids)
            with torch.no_grad():
                type_emb = self.type_embedding(type_ids_tensor).cpu().numpy()  # [n_nodes, feature_dim]
                attr_emb = self.attr_embedding(attr_ids_tensor).cpu().numpy()  # [n_nodes, attr_dim]
                node_features = np.concatenate([type_emb, attr_emb], axis=1)  # [n_nodes, feature_dim+attr_dim]
            return self._pad_graph(node_features, adj_matrix, n_nodes)
        except Exception as e:
            return self._create_empty_input()
    
    def _pad_graph(self, node_features, adj_matrix, n_nodes):
        """填充图到固定大小"""
        if n_nodes > self.max_nodes:
            # 截断
            node_features = node_features[:self.max_nodes]
            adj_matrix = adj_matrix[:self.max_nodes, :self.max_nodes]
            n_nodes = self.max_nodes
        else:
            # 填充
            padded_features = np.zeros((self.max_nodes, node_features.shape[1]))
            padded_features[:n_nodes] = node_features
            
            padded_adj = np.zeros((self.max_nodes, self.max_nodes))
            padded_adj[:n_nodes, :n_nodes] = adj_matrix
            
            node_features = padded_features
            adj_matrix = padded_adj
        
        # 确保特征维度固定为「类型 + 属性」拼接宽度
        if node_features.shape[1] != self.node_feature_dim:
            if node_features.shape[1] > self.node_feature_dim:
                node_features = node_features[:, :self.node_feature_dim]
            else:
                padded = np.zeros((node_features.shape[0], self.node_feature_dim))
                padded[:, :node_features.shape[1]] = node_features
                node_features = padded
        
        # 创建mask
        mask = np.zeros(self.max_nodes)
        mask[:n_nodes] = 1
        
        return {
            'node_features': node_features,
            'adj_matrix': adj_matrix,
            'mask': mask,
            'n_nodes': n_nodes
        }
    
    def _create_empty_input(self):
        """创建空的输入"""
        return {
            'node_features': np.zeros((self.max_nodes, self.node_feature_dim)),
            'adj_matrix': np.zeros((self.max_nodes, self.max_nodes)),
            'mask': np.zeros(self.max_nodes),
            'n_nodes': 0
        } 

    def _init_type_embedding(self):
        import torch.nn as nn
        # 如果type_vocab为空，默认加一个Unknown
        if not self.type_vocab:
            self.type_vocab = {'Unknown': 0}
        self.type_list = list(self.type_vocab.keys())
        vocab_size = len(self.type_list)
        self.type_embedding = nn.Embedding(vocab_size, self.feature_dim) 