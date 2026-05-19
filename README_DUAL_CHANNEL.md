# 双通道代码搜索模型：CodeBERT + Graph-BERT

这个项目实现了一个双通道融合的代码搜索模型，结合了CodeBERT的代码语义理解和Graph-BERT的AST结构分析。

## 架构概述

### 双通道设计
- **CodeBERT通道**：使用预训练的CodeBERT模型处理代码文本，捕获语义信息
- **Graph-BERT通道**：使用Graph-BERT处理AST图结构，捕获语法结构信息
- **融合策略**：支持多种融合方法（concat、add、attention、gate）

### 核心组件

1. **Graph-BERT编码器** (`src/graph_bert_encoder.py`)
   - 基于Transformer的图神经网络
   - 处理AST节点和边信息
   - 支持动态AST生成

2. **双通道分类器** (`src/dual_channel_classifier.py`)
   - 融合CodeBERT和Graph-BERT特征
   - 支持多种融合策略
   - 端到端训练

3. **训练脚本** (`src/run_dual_channel.py`)
   - 基于原始run_classifier.py修改
   - 支持双通道数据加载
   - 兼容原始数据集格式

## 安装依赖

```bash
pip install torch transformers javalang numpy tqdm tensorboardX
```

## 使用方法

### 1. 测试模型

```bash
python test_dual_channel.py
```

### 2. 单项目训练

```bash
# 使用批处理脚本
train_dual_channel.bat

# 或直接运行Python脚本
python src/run_dual_channel.py \
    --data_dir codesearch/go_empty \
    --model_type roberta \
    --model_name_or_path hf_codebert_base \
    --task_name codesearch \
    --output_dir model_output_dual_channel_camel \
    --do_train \
    --do_eval \
    --max_seq_length 128 \
    --num_train_epochs 10 \
    --learning_rate 1e-5 \
    --per_gpu_train_batch_size 8 \
    --fusion_method concat \
    --train_file camel-train.txt
```

### 3. 多项目训练

```bash
train_all_projects_dual_channel.bat
```

## 融合方法

### 1. Concat 
```python
fused_representation = torch.cat([code_representation, ast_representation], dim=-1)
```
- 简单拼接两个特征向量
- 输出维度 = 2 × hidden_size

### 2. Add
```python
fused_representation = code_representation + ast_representation
```
- 元素级相加
- 输出维度 = hidden_size

### 3. Attention  (默认)
```python
attn_output, _ = self.attention(query=code_representation, key=ast_representation, value=ast_representation)
fused_representation = code_representation + attn_output
```
- 使用注意力机制融合
- 输出维度 = hidden_size

### 4. Gate
```python
gate = self.gate(torch.cat([code_representation, ast_representation], dim=-1))
fused_representation = gate * code_representation + (1 - gate) * ast_representation
```
- 使用门控机制选择特征
- 输出维度 = hidden_size

## 数据集格式

支持原始的数据集格式：
```
label<CODESPLIT>comment<CODESPLIT>class_name<CODESPLIT>code
```

例如：
```
1<CODESPLIT>website<CODESPLIT>TestClass<CODESPLIT>public class TestClass { ... }
```

## 模型配置

### Graph-BERT参数
- `input_dim`: 节点特征维度 (默认: 50)
- `hidden_dim`: 隐藏层维度 (默认: 128)
- `output_dim`: 输出维度 (默认: 768)
- `num_layers`: 层数 (默认: 6)
- `num_heads`: 注意力头数 (默认: 8)
- `max_nodes`: 最大节点数 (默认: 400)

### 训练参数
- `learning_rate`: 学习率 (默认: 1e-5)
- `batch_size`: 批次大小 (默认: 8)
- `num_epochs`: 训练轮数 (默认: 10)
- `max_seq_length`: 最大序列长度 (默认: 512)

## 输出结果

训练完成后，模型会保存在指定的输出目录中：
```
model_output_dual_channel_[project]/
├── checkpoint-best/
│   ├── eval_results.txt
│   ├── model.safetensors
│   └── config.json
├── checkpoint-last/
│   ├── model.safetensors
│   └── optimizer.pt
└── training_args.bin
```

## 性能优化

1. **内存优化**
   - 使用较小的max_nodes值
   - 调整batch_size
   - 启用梯度累积

2. **速度优化**
   - 使用GPU训练
   - 启用混合精度训练 (--fp16)
   - 使用数据缓存

3. **精度优化**
   - 调整学习率
   - 使用不同的融合方法
   - 增加训练轮数

## 故障排除

### 常见问题

1. **内存不足**
   - 减小batch_size
   - 减小max_seq_length
   - 减小max_nodes

2. **AST解析错误**
   - 检查代码语法
   - 处理空代码情况
   - 使用try-catch包装

3. **模型加载失败**
   - 检查模型路径
   - 确保依赖版本兼容
   - 检查CUDA版本

### 调试技巧

1. 使用测试脚本验证模型
2. 检查数据格式
3. 监控GPU内存使用
4. 查看训练日志

## 扩展功能

### 自定义AST特征
可以修改`ASTToGraphBert`类来添加更多AST特征：
- 节点深度
- 子树大小
- 节点类型统计

### 新的融合方法
可以在`DualChannelClassifier`中添加新的融合策略：
- 加权融合
- 层次融合
- 动态融合

### 多语言支持
可以扩展支持其他编程语言：
- Python (ast模块)
- C++ (clang)
- JavaScript (esprima)

## 引用

如果使用本代码，请引用相关论文：
- CodeBERT: A Pre-Trained Model for Programming and Natural Languages
- Graph-BERT: Only Attention is Needed for Learning Graph Representations 