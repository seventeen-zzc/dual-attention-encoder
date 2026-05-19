# coding=utf-8
"""双通道分类器：CodeBERT + Graph-BERT"""
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel, RobertaConfig, BertConfig, BertPreTrainedModel
from graph_bert_encoder import GraphBertEncoder

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        
        # 处理alpha参数维度
        if isinstance(self.alpha, torch.Tensor):
            # 如果alpha是tensor，需要根据targets选择对应的alpha值
            alpha_t = self.alpha[targets]
        else:
            alpha_t = self.alpha
        
        focal_loss = alpha_t * (1-pt)**self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class DualChannelClassifier(BertPreTrainedModel):
    """双通道融合分类器：CodeBERT + Graph-BERT"""
    
    def __init__(
        self,
        config,
        fusion_method="attention",
        codebert_model_name=None,
        loss_type="weighted_bce",
        pos_weight=2.0,
        dropout=0.1,
        graph_max_nodes=None,
    ):
        super(DualChannelClassifier, self).__init__(config)
        
        self.fusion_method = fusion_method
        self.loss_type = loss_type  # 新增：损失函数类型
        self.pos_weight = pos_weight  # 新增：正类权重
        self.num_labels = config.num_labels
        self.config = config
        self.dropout_prob = dropout
        if graph_max_nodes is None:
            graph_max_nodes = getattr(config, "graph_max_nodes", 400)
        self.graph_max_nodes = int(graph_max_nodes)
        
        # Determine CodeBERT model name (prefer explicit arg, then config, then default)
        if codebert_model_name is not None and str(codebert_model_name).strip() != "":
            codebert_model_name = codebert_model_name
        elif hasattr(config, 'codebert_model_name') and getattr(config, 'codebert_model_name'):
            codebert_model_name = getattr(config, 'codebert_model_name')
        else:
            codebert_model_name = 'microsoft/codebert-base'

        # CodeBERT 编码器
        if codebert_model_name is None:
            codebert_model_name = "microsoft/codebert-base"
        try:
            self.codebert = RobertaModel.from_pretrained(codebert_model_name, local_files_only=True)
        except Exception as e:
            print(f"Failed to load model with local_files_only=True: {e}")
            # 尝试使用trust_remote_code=True和local_files_only=True
            self.codebert = RobertaModel.from_pretrained(
                codebert_model_name,
                local_files_only=True,
                trust_remote_code=True,
                ignore_mismatched_sizes=True
            )
        
        # Graph-BERT编码器
        # 与 ASTToGraphBert 默认一致：type 50 + attr 16 = 66；若改 feature_dim/attr_dim 需同步 config.graph_input_dim
        self.graph_bert = GraphBertEncoder(
            input_dim=getattr(config, 'graph_input_dim', 66),
            hidden_dim=getattr(config, 'graph_hidden_dim', 128),
            output_dim=config.hidden_size,
            num_layers=getattr(config, 'graph_num_layers', 6),
            num_heads=getattr(config, 'graph_num_heads', 8),
            dropout=self.dropout_prob,
            max_nodes=self.graph_max_nodes,
        )
        
        # 融合方法
        fusion_size = config.hidden_size # Default fusion size
        if fusion_method == "concat":
            self.fusion_dense = nn.Linear(config.hidden_size * 2, config.hidden_size)
            fusion_size = config.hidden_size * 2
        elif fusion_method == "add":
            fusion_size = config.hidden_size
        elif fusion_method == "attention":
            # 样本级动态注意力：为每个样本生成两路权重（CodeBERT vs GraphBERT）
            # combined: [batch, 2*hidden] -> scores: [batch, 2] -> weights: [batch, 2]
            self.sample_attention = nn.Sequential(
                nn.Linear(config.hidden_size * 2, config.hidden_size),
                nn.ReLU(),
                nn.Linear(config.hidden_size, 2),
            )
            fusion_size = config.hidden_size
        elif fusion_method == 'gate':
            self.gate = nn.Linear(config.hidden_size * 2, config.hidden_size)
            fusion_size = config.hidden_size

        # 分类头（2层MLP+LayerNorm+Dropout+ReLU）
        self.classifier = nn.Sequential(
            nn.Linear(fusion_size, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(config.hidden_size, config.num_labels)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, 
                input_ids=None, 
                attention_mask=None, 
                token_type_ids=None,
                node_features=None,
                adj_matrix=None,
                ast_mask=None,
                labels=None):
        """
        Args:
            input_ids: CodeBERT输入token ids
            attention_mask: CodeBERT注意力掩码
            token_type_ids: CodeBERT token类型
            node_features: Graph-BERT节点特征
            adj_matrix: Graph-BERT邻接矩阵
            ast_mask: Graph-BERT节点掩码
            labels: 标签
        """
        
        # CodeBERT编码
        codebert_outputs = self.codebert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        code_representation = codebert_outputs.pooler_output  # [batch_size, hidden_size]
        
        # Graph-BERT编码
        if node_features is not None and adj_matrix is not None:
            ast_representation = self.graph_bert(
                node_features=node_features,
                adj_matrix=adj_matrix,
                mask=ast_mask
            )  # [batch_size, hidden_size]
        else:
            # 如果没有AST信息，使用零向量
            ast_representation = torch.zeros_like(code_representation)
        
        # 特征融合
        if self.fusion_method == "concat":
            fused_representation = torch.cat([code_representation, ast_representation], dim=-1)
        elif self.fusion_method == "add":
            fused_representation = code_representation + ast_representation
        elif self.fusion_method == "attention":
            # 样本级动态注意力融合：对每个样本计算 CodeBERT/GraphBERT 的权重
            combined = torch.cat([code_representation, ast_representation], dim=-1)  # [batch, 2*hidden]
            scores = self.sample_attention(combined)  # [batch, 2]
            weights = F.softmax(scores, dim=-1)  # [batch, 2]

            w_code = weights[:, 0].unsqueeze(-1)  # [batch, 1]
            w_ast = weights[:, 1].unsqueeze(-1)   # [batch, 1]
            fused_representation = w_code * code_representation + w_ast * ast_representation
        elif self.fusion_method == "gate":
            # 使用门控机制融合
            combined = torch.cat([code_representation, ast_representation], dim=-1)
            gate = self.gate(combined)
            fused_representation = gate * code_representation + (1 - gate) * ast_representation
        else:
            # 默认使用concat方法
            fused_representation = torch.cat([code_representation, ast_representation], dim=-1)
        
        # 分类
        logits = self.classifier(fused_representation)
        
        outputs = (logits,)
        
        if labels is not None:
            if self.num_labels == 1:
                # 回归任务
                loss_fct = nn.MSELoss()
                loss = loss_fct(logits.squeeze(), labels.squeeze())
            else:
                # 分类任务 - 支持Focal Loss和BCEWithLogitsLoss
                if labels.numel() > 0:
                    unique_labels, counts = torch.unique(labels, return_counts=True)
                    if len(unique_labels) == 2:
                        total_samples = labels.numel()
                        pos_count = counts[1] if len(counts) > 1 else 0
                        neg_count = total_samples - pos_count
                        if pos_count > 0 and neg_count > 0:
                            pos_weight = (neg_count / pos_count) * self.pos_weight
                        else:
                            pos_weight = 1.0
                        print(f"Debug - Pos count: {pos_count}, Neg count: {neg_count}, Pos weight: {pos_weight:.4f}")
                        logits_binary = logits[:, 1:2]  # [batch_size, 1]
                        labels_binary = labels.float().view(-1, 1)
                        if self.loss_type == "focal":
                            # 使用Focal Loss
                            loss_fct = FocalLoss(alpha=pos_weight, gamma=2, reduction='mean')
                            loss = loss_fct(logits_binary, labels_binary)
                        else:
                            # 默认BCEWithLogitsLoss
                            pos_weight_tensor = torch.tensor([pos_weight], device=labels.device)
                            loss_fct = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
                            loss = loss_fct(logits_binary, labels_binary)
                    else:
                        loss_fct = nn.CrossEntropyLoss()
                        loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
                else:
                    loss_fct = nn.CrossEntropyLoss()
                    loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
                
                # 添加更详细的调试信息
                with torch.no_grad():
                    preds = torch.argmax(logits, dim=-1)
                    correct = (preds == labels).sum().item()
                    total = labels.numel()
                    
                    # 计算每个类别的预测数量
                    pred_0 = (preds == 0).sum().item()
                    pred_1 = (preds == 1).sum().item()
                    label_0 = (labels == 0).sum().item()
                    label_1 = (labels == 1).sum().item()
                    
                    print(f"Debug - Correct: {correct}/{total}, Accuracy: {correct/total:.4f}")
                    print(f"Debug - Predictions: 0={pred_0}, 1={pred_1}")
                    print(f"Debug - Labels: 0={label_0}, 1={label_1}")
                    print(f"Debug - Logits range: [{logits.min():.4f}, {logits.max():.4f}]")
                    print(f"Debug - Logits mean: {logits.mean():.4f}")
            outputs = (loss,) + outputs
        
        return outputs

    def save_pretrained(self, save_directory):
        """保存模型到指定目录"""
        if not os.path.exists(save_directory):
            os.makedirs(save_directory)
        
        # 保存配置
        config_dict = {
            "num_labels": self.num_labels,
            "hidden_size": self.config.hidden_size,
            "hidden_dropout_prob": self.config.hidden_dropout_prob,
            "fusion_method": self.fusion_method,
            "pos_weight": self.pos_weight
        }
        
        config_path = os.path.join(save_directory, "config.json")
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        # 保存模型权重
        model_path = os.path.join(save_directory, "pytorch_model.bin")
        torch.save(self.state_dict(), model_path)
        
        # 保存CodeBERT
        codebert_path = os.path.join(save_directory, "codebert")
        self.codebert.save_pretrained(codebert_path)
    
    @classmethod
    def from_pretrained(
        cls,
        model_path,
        config=None,
        fusion_method="concat",
        from_tf=None,
        **kwargs,
    ):
        """兼容transformers的from_pretrained接口，优先用transformers自动下载"""
        from transformers import RobertaConfig, RobertaModel
        import torch
        import os
        try:
            if config is None:
                config = RobertaConfig.from_pretrained(model_path, local_files_only=True)
            codebert = RobertaModel.from_pretrained(model_path, config=config, local_files_only=True)
            # Ensure the classifier uses the same local path for CodeBERT
            model = cls(config, fusion_method=fusion_method, codebert_model_name=model_path, **kwargs)
            model.codebert = codebert
            return model
        except Exception as e:
            print(f"Transformers加载失败，尝试本地加载: {e}")
            # 兼容本地权重加载
            if config is None:
                config = RobertaConfig.from_pretrained(model_path)
            model = cls(config, fusion_method=fusion_method, codebert_model_name=model_path, **kwargs)
            state_dict = torch.load(os.path.join(model_path, 'pytorch_model.bin'), map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
            return model

class DualChannelDataset(torch.utils.data.Dataset):
    """双通道数据集"""
    
    def __init__(self, 
                 examples, 
                 tokenizer, 
                 ast_converter,
                 max_length=128,
                 label_list=None):
        self.examples = examples
        self.tokenizer = tokenizer
        self.ast_converter = ast_converter
        self.max_length = max_length
        self.label_list = label_list
        
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # 处理文本：将 text_a（关键词/句子描述）和 text_b（代码）组合
        text_a = example.text_a if hasattr(example, 'text_a') and example.text_a else ""
        code_text = example.text_b if hasattr(example, 'text_b') and example.text_b else ""
        if not code_text:
            code_text = " "  # 空代码用空格代替
        
        # CodeBERT tokenization: 使用 text_a 和 text_b 的组合
        # 格式: [CLS] text_a [SEP] text_b [SEP]
        if text_a:
            encoding = self.tokenizer(
                text_a,
                code_text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
        else:
            # 如果 text_a 为空，只使用 text_b
            encoding = self.tokenizer(
                code_text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
        
        # AST处理
        ast_data = self.ast_converter.ast_to_graphbert_input(code_text)
        
        # 确保所有数据都是正确的格式
        node_features = torch.FloatTensor(ast_data['node_features'])  # [max_nodes, feature_dim]
        adj_matrix = torch.FloatTensor(ast_data['adj_matrix'])  # [max_nodes, max_nodes]
        ast_mask = torch.FloatTensor(ast_data['mask'])  # [max_nodes]
        
        # 转换为tensor
        item = {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'token_type_ids': encoding.get('token_type_ids', torch.zeros_like(encoding['input_ids'])).squeeze(),
            'node_features': node_features,
            'adj_matrix': adj_matrix,
            'ast_mask': ast_mask,
            'labels': torch.tensor(int(example.label), dtype=torch.long)
        }
        
        return item

def collate_fn(batch):
    """批处理函数"""
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    token_type_ids = torch.stack([item['token_type_ids'] for item in batch])
    
    # 对于AST数据，需要添加batch维度
    node_features = torch.stack([item['node_features'] for item in batch])  # [batch_size, max_nodes, feature_dim]
    adj_matrix = torch.stack([item['adj_matrix'] for item in batch])  # [batch_size, max_nodes, max_nodes]
    ast_mask = torch.stack([item['ast_mask'] for item in batch])  # [batch_size, max_nodes]
    
    labels = torch.stack([item['labels'] for item in batch])
    
    return (input_ids, attention_mask, token_type_ids, node_features, adj_matrix, ast_mask, labels) 