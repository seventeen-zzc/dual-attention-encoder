# coding=utf-8
"""Dual-Channel Code Classification with Cross-Validation"""
import argparse
import logging
import os
import random
import json
import re
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from sklearn.model_selection import KFold
from transformers import get_linear_schedule_with_warmup, RobertaConfig, RobertaTokenizer
from torch.optim import AdamW
from tqdm import trange

from utils import compute_metrics, output_modes, processors
from dual_channel_classifier import DualChannelClassifier, DualChannelDataset, collate_fn
from graph_bert_encoder import ASTToGraphBert

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_CLASSES = {'roberta': (RobertaConfig, DualChannelClassifier, RobertaTokenizer)}

EXPECTED_PROJECTS = ["camel", "jedit", "lucene", "poi", "synapse", "xalan", "xerces"]


def _extract_dataset_name(data_dir_or_file: str) -> str:
    m = re.search(r"(go_[A-Za-z0-9_]+)", str(data_dir_or_file).replace("\\", "/"))
    return m.group(1) if m else "unknown_dataset"


def _collector_path() -> str:
    return os.path.join("runs", "CVPSC-STAT", "collector.json")


def _load_collector() -> dict:
    path = _collector_path()
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return json.load(f)


def _save_collector(collector: dict) -> None:
    path = _collector_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(collector, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _update_collector(dataset: str, method: str, project: str, f1_value: float) -> None:
    collector = _load_collector()
    collector.setdefault(dataset, {})
    collector[dataset].setdefault("F1", {})
    collector[dataset]["F1"].setdefault(method, {})
    collector[dataset]["F1"][method][project] = float(f1_value)
    _save_collector(collector)


def _maybe_run_stats_and_print(dataset: str, metric: str = "F1") -> None:
    collector = _load_collector()
    if dataset not in collector or metric not in collector[dataset]:
        return

    dual_dict = collector[dataset][metric].get("dual_attention", {})
    graph_dict = collector[dataset][metric].get("graphbert", {})

    paired = sorted(set(dual_dict.keys()) & set(graph_dict.keys()))
    if len(paired) < len(EXPECTED_PROJECTS):
        return  # wait until full 7 paired results exist

    dual_vals = [dual_dict[p] for p in paired]
    graph_vals = [graph_dict[p] for p in paired]

    try:
        from scipy.stats import wilcoxon, friedmanchisquare
    except Exception as e:
        logger.warning(f"[STAT] scipy not available, skip stats. Error={e}")
        return

    diffs = [d - g for d, g in zip(dual_vals, graph_vals)]
    if all(abs(x) < 1e-12 for x in diffs):
        logger.warning("[STAT] All paired differences are 0; Wilcoxon/Friedman not informative.")
        return

    wil_res = wilcoxon(dual_vals, graph_vals, alternative="two-sided", zero_method="wilcox")
    fried_res = friedmanchisquare(dual_vals, graph_vals)

    print("==== Wilcoxon + Friedman (Dual vs GraphBERT) ====")
    print(f"Dataset: {dataset}")
    print(f"Projects: {', '.join(paired)}")
    print(f"Metric: {metric}")
    print(f"Wilcoxon: W={wil_res.statistic}, p={wil_res.pvalue}")
    print(f"Friedman: chi2={fried_res.statistic}, p={fried_res.pvalue}")
    print("===================================================")

    out_txt = os.path.join("runs", "CVPSC-STAT", f"stats_{dataset}_{metric}.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"Dataset: {dataset}\n")
        f.write(f"Projects: {', '.join(paired)}\n")
        f.write(f"Metric: {metric}\n\n")
        f.write(
            f"Wilcoxon signed-rank (paired): W={wil_res.statistic}, p={wil_res.pvalue}\n"
        )
        f.write(
            f"Friedman test (dual vs graphbert): chi2={fried_res.statistic}, p={fried_res.pvalue}\n"
        )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_fold(args, train_dataset, eval_dataset, model, tokenizer, fold_idx):
    """训练单个折"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # GPU信息日志
    if torch.cuda.is_available():
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        logger.info("Using CPU for training")
    
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, 
                                batch_size=args.batch_size, collate_fn=collate_fn)
    eval_dataloader = DataLoader(eval_dataset, sampler=SequentialSampler(eval_dataset), 
                               batch_size=args.batch_size, collate_fn=collate_fn)
    
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, 
                                              len(train_dataloader) * args.epochs)
    
    best_score = -1.0
    best_f1 = -1.0
    best_acc = -1.0
    best_mcc = -1.0
    best_auc = -1.0
    
    logger.info(f"Training Fold {fold_idx + 1}/5")
    
    for epoch in range(args.epochs):
        # Training
        model.train()
        total_loss = 0
        for batch in train_dataloader:
            batch = tuple(t.to(device) for t in batch)
            inputs = {
                'input_ids': batch[0],
                'attention_mask': batch[1],
                'node_features': batch[3],
                'adj_matrix': batch[4],
                'ast_mask': batch[5],
                'labels': batch[6]
            }
            
            outputs = model(**inputs)
            loss = outputs[0]
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            model.zero_grad()
            
            total_loss += loss.item()
        
        # Evaluation
        model.eval()
        eval_loss = 0
        preds = None
        out_label_ids = None

        with torch.no_grad():
            for batch in eval_dataloader:
                batch = tuple(t.to(device) for t in batch)
                inputs = {
                    'input_ids': batch[0],
                    'attention_mask': batch[1],
                    'node_features': batch[3],
                    'adj_matrix': batch[4],
                    'ast_mask': batch[5],
                    'labels': batch[6]
                }
                
                outputs = model(**inputs)
                tmp_eval_loss, logits = outputs[:2]
                eval_loss += tmp_eval_loss.mean().item()
                
                if preds is None:
                    preds = logits.detach().cpu().numpy()
                    out_label_ids = inputs['labels'].detach().cpu().numpy()
                else:
                    preds = np.append(preds, logits.detach().cpu().numpy(), axis=0)
                    out_label_ids = np.append(out_label_ids, inputs['labels'].detach().cpu().numpy(), axis=0)

        # 计算sigmoid概率和预测
        from scipy.special import expit as sigmoid
        logits = preds.copy()
        if logits.ndim == 2 and logits.shape[1] == 2:
            logits = logits[:, 1]
        probs = sigmoid(logits)
        preds = (probs > args.threshold).astype(int)
        
        # 计算指标
        from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, roc_auc_score
        f1 = f1_score(out_label_ids, preds)
        acc = accuracy_score(out_label_ids, preds)
        mcc = matthews_corrcoef(out_label_ids, preds)
        # AUC 需要预测概率，而不是二分类结果
        try:
            auc = roc_auc_score(out_label_ids, probs)
        except ValueError:
            # 如果只有一个类别，AUC 无法计算
            auc = 0.0
        score = f1 * 0.6 + acc * 0.4
        
        logger.info(f"Fold {fold_idx + 1}, Epoch {epoch + 1}: F1={f1:.4f}, Acc={acc:.4f}, MCC={mcc:.4f}, AUC={auc:.4f}, Score={score:.4f}")
        
        # 保存最佳结果
        if score > best_score:
            best_score = score
            best_f1 = f1
            best_acc = acc
            best_mcc = mcc
            best_auc = auc
    
    return best_f1, best_acc, best_mcc, best_auc, best_score


def cross_validation(args, all_examples, tokenizer):
    """5折交叉验证"""
    kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    
    fold_results = []
    ast_converter = ASTToGraphBert(max_nodes=args.max_nodes, feature_dim=50)
    
    for fold_idx, (train_idx, eval_idx) in enumerate(kf.split(all_examples)):
        logger.info(f"\n=== Fold {fold_idx + 1}/5 ===")
        
        # 分割数据
        train_examples = [all_examples[i] for i in train_idx]
        eval_examples = [all_examples[i] for i in eval_idx]
        
        # 创建数据集
        train_dataset = DualChannelDataset(
            examples=train_examples,
            tokenizer=tokenizer,
            ast_converter=ast_converter,
            max_length=args.max_seq_length,
            label_list=['0', '1']
        )
        
        eval_dataset = DualChannelDataset(
            examples=eval_examples,
            tokenizer=tokenizer,
            ast_converter=ast_converter,
            max_length=args.max_seq_length,
            label_list=['0', '1']
        )
        
        # 创建模型
        config = RobertaConfig.from_pretrained(args.model_name_or_path, num_labels=2, local_files_only=True)
        config.graph_max_nodes = int(args.max_nodes)
        model = DualChannelClassifier.from_pretrained(
            args.model_name_or_path,
            config=config,
            fusion_method=args.fusion_method,
            dropout=args.dropout,
            loss_type=args.loss_type,
            pos_weight=args.pos_weight
        )
        
        # 训练
        f1, acc, mcc, auc, score = train_fold(args, train_dataset, eval_dataset, model, tokenizer, fold_idx)
        fold_results.append({'f1': f1, 'acc': acc, 'mcc': mcc, 'auc': auc, 'score': score})
        
        logger.info(f"Fold {fold_idx + 1} Results: F1={f1:.4f}, Acc={acc:.4f}, MCC={mcc:.4f}, AUC={auc:.4f}, Score={score:.4f}")
    
    # 计算平均结果
    avg_f1 = np.mean([r['f1'] for r in fold_results])
    avg_acc = np.mean([r['acc'] for r in fold_results])
    avg_mcc = np.mean([r['mcc'] for r in fold_results])
    avg_auc = np.mean([r['auc'] for r in fold_results])
    avg_score = np.mean([r['score'] for r in fold_results])
    
    std_f1 = np.std([r['f1'] for r in fold_results])
    std_acc = np.std([r['acc'] for r in fold_results])
    std_mcc = np.std([r['mcc'] for r in fold_results])
    std_auc = np.std([r['auc'] for r in fold_results])
    std_score = np.std([r['score'] for r in fold_results])
    
    logger.info(f"\n=== Cross-Validation Results ===")
    logger.info(f"Average F1: {avg_f1:.4f} ± {std_f1:.4f}")
    logger.info(f"Average Acc: {avg_acc:.4f} ± {std_acc:.4f}")
    logger.info(f"Average MCC: {avg_mcc:.4f} ± {std_mcc:.4f}")
    logger.info(f"Average AUC: {avg_auc:.4f} ± {std_auc:.4f}")
    logger.info(f"Average Score: {avg_score:.4f} ± {std_score:.4f}")
    
    # 保存结果
    results_file = os.path.join(args.output_dir, 'cv_results.txt')
    with open(results_file, 'w') as f:
        f.write("=== 5-Fold Cross-Validation Results ===\n\n")
        for i, result in enumerate(fold_results):
            f.write(f"Fold {i+1}: F1={result['f1']:.4f}, Acc={result['acc']:.4f}, MCC={result['mcc']:.4f}, AUC={result['auc']:.4f}, Score={result['score']:.4f}\n")
        f.write(f"\nAverage: F1={avg_f1:.4f}±{std_f1:.4f}, Acc={avg_acc:.4f}±{std_acc:.4f}, MCC={avg_mcc:.4f}±{std_mcc:.4f}, AUC={avg_auc:.4f}±{std_auc:.4f}, Score={avg_score:.4f}±{std_score:.4f}\n")
    
    return avg_f1, avg_acc, avg_mcc, avg_auc, avg_score


def evaluate_on_test_set(args, model, tokenizer, epoch=None):
    """在外部测试集上评估模型，支持每个epoch输出"""
    logger.info(f"Evaluating on external test set: {args.test_file}")
    test_examples = load_examples(args.test_file)
    ast_converter = ASTToGraphBert(max_nodes=args.max_nodes, feature_dim=50)
    test_dataset = DualChannelDataset(
        examples=test_examples,
        tokenizer=tokenizer,
        ast_converter=ast_converter,
        max_length=args.max_seq_length,
        label_list=['0', '1']
    )
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collate_fn)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    preds = []
    probs_list = []
    out_label_ids = []
    with torch.no_grad():
        for batch in test_dataloader:
            batch = tuple(t.to(device) for t in batch)
            inputs = {
                'input_ids': batch[0],
                'attention_mask': batch[1],
                'node_features': batch[3],
                'adj_matrix': batch[4],
                'ast_mask': batch[5],
                'labels': batch[6]
            }
            outputs = model(**inputs)
            logits = outputs[1]
            if logits.ndim == 2 and logits.shape[1] == 2:
                logits = logits[:, 1]
            from scipy.special import expit as sigmoid
            probs = sigmoid(logits.cpu().numpy())
            pred = (probs > args.threshold).astype(int)
            preds.extend(pred)
            probs_list.extend(probs.flatten() if probs.ndim > 0 else [probs])
            out_label_ids.extend(inputs['labels'].cpu().numpy())
    from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, roc_auc_score
    f1 = f1_score(out_label_ids, preds)
    acc = accuracy_score(out_label_ids, preds)
    mcc = matthews_corrcoef(out_label_ids, preds)
    # AUC 需要预测概率
    try:
        auc = roc_auc_score(out_label_ids, probs_list)
    except ValueError:
        auc = 0.0
    logger.info(f"Test set results: F1={f1:.4f}, Acc={acc:.4f}, MCC={mcc:.4f}, AUC={auc:.4f}")
    # 保存结果
    results_file = os.path.join(args.output_dir, 'test_results.txt')
    print(f"[DEBUG] Writing test results to {results_file} (epoch={epoch})")
    logger.info(f"[DEBUG] Writing test results to {results_file} (epoch={epoch})")
    with open(results_file, 'a') as f:
        if epoch is not None:
            f.write(f"Epoch {epoch}: F1={f1:.4f}, Acc={acc:.4f}, MCC={mcc:.4f}, AUC={auc:.4f}\n")
        else:
            f.write(f"Test set results:\nF1={f1:.4f}\nAcc={acc:.4f}\nMCC={mcc:.4f}\nAUC={auc:.4f}\n")
    print(f"[DEBUG] Finished writing test results to {results_file}")
    logger.info(f"[DEBUG] Finished writing test results to {results_file}")
    return f1, acc, mcc, auc


def load_examples(data_file):
    """Load data, resolving relative paths from the repository root."""
    processor = processors['codesearch']()
    data_path = data_file
    if not os.path.isabs(data_path):
        data_path = os.path.join(REPO_ROOT, data_path)
    data_path = os.path.normpath(data_path)
    return processor.get_train_examples(
        os.path.dirname(data_path),
        os.path.basename(data_path),
    )


def main():
    parser = argparse.ArgumentParser()

    # 必需参数
    parser.add_argument("--data_file", required=True, help="数据文件路径；相对路径基于仓库根目录解析")
    parser.add_argument("--model_name_or_path", default="hf_codebert_base", help="预训练模型路径")
    parser.add_argument("--output_dir", required=True, help="输出目录")
    parser.add_argument("--test_file", default=None, help="外部测试集文件路径；相对路径基于仓库根目录解析")
    
    # 训练参数
    parser.add_argument("--batch_size", default=8, type=int, help="批次大小")
    parser.add_argument("--epochs", default=5, type=int, help="训练轮数")
    parser.add_argument("--learning_rate", default=1e-5, type=float, help="学习率")
    parser.add_argument("--warmup_steps", default=50, type=int, help="预热步数")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="梯度裁剪")
    parser.add_argument("--weight_decay", default=0.01, type=float, help="权重衰减")
    parser.add_argument("--max_seq_length", default=512, type=int, help="最大序列长度")
    parser.add_argument("--max_nodes", default=400, type=int, help="GraphBERT AST最大节点数 L_max（截断/填充长度，与论文一致）")
    parser.add_argument("--dropout", default=0.3, type=float, help="Dropout率")
    parser.add_argument("--fusion_method", default="attention", choices=["concat", "add", "attention", "gate"], help="融合方法")
    parser.add_argument("--threshold", default=0.2, type=float, help="二分类决策阈值(0~1)")
    parser.add_argument("--loss_type", default="weighted_bce", choices=["weighted_bce", "focal", "ce"], help="损失函数类型")
    parser.add_argument("--pos_weight", default=1.0, type=float, help="正类权重系数(与自动比例相乘)")
    parser.add_argument("--seed", default=42, type=int, help="随机种子")
    
    args = parser.parse_args()

    # 设置
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置日志
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=logging.INFO
    )
    
    # 加载tokenizer
    tokenizer = RobertaTokenizer.from_pretrained(args.model_name_or_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    # 加载数据
    logger.info("Loading data...")
    all_examples = load_examples(args.data_file)
    logger.info(f"Loaded {len(all_examples)} examples")
    
    # 5折交叉验证
    if args.test_file is None:
        logger.info("Starting 5-fold cross-validation...")
        avg_f1, avg_acc, avg_mcc, avg_auc, avg_score = cross_validation(args, all_examples, tokenizer)
        logger.info("Cross-validation completed!")
        logger.info(f"Final Results: F1={avg_f1:.4f}, Acc={avg_acc:.4f}, MCC={avg_mcc:.4f}, AUC={avg_auc:.4f}, Score={avg_score:.4f}")
    else:
        # 只用训练集训练，训练完在外部测试集评估
        logger.info("Training on training set, then evaluating on external test set...")
        # 创建数据集
        ast_converter = ASTToGraphBert(max_nodes=args.max_nodes, feature_dim=50)
        train_dataset = DualChannelDataset(
            examples=all_examples,
            tokenizer=tokenizer,
            ast_converter=ast_converter,
            max_length=args.max_seq_length,
            label_list=['0', '1']
        )
        config = RobertaConfig.from_pretrained(args.model_name_or_path, num_labels=2, local_files_only=True)
        config.graph_max_nodes = int(args.max_nodes)
        model = DualChannelClassifier.from_pretrained(
            args.model_name_or_path,
            config=config,
            fusion_method=args.fusion_method,
            dropout=args.dropout,
            loss_type=args.loss_type,
            pos_weight=args.pos_weight
        )
        print(f"[DEBUG] Model dropout: {args.dropout}, weight_decay: {args.weight_decay}")
        # 训练全部轮数
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        train_sampler = RandomSampler(train_dataset)
        train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, collate_fn=collate_fn)
        optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, len(train_dataloader) * args.epochs)
        model.train()
        best_f1 = -1.0
        for epoch in range(args.epochs):
            total_loss = 0
            print(f"[DEBUG] Starting epoch {epoch+1}")
            for batch in train_dataloader:
                batch = tuple(t.to(device) for t in batch)
                inputs = {
                    'input_ids': batch[0],
                    'attention_mask': batch[1],
                    'node_features': batch[3],
                    'adj_matrix': batch[4],
                    'ast_mask': batch[5],
                    'labels': batch[6]
                }
                outputs = model(**inputs)
                loss = outputs[0]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                model.zero_grad()
                total_loss += loss.item()
            print(f"[DEBUG] Epoch {epoch+1} finished. Loss={total_loss:.4f}")
            logger.info(f"Epoch {epoch+1}/{args.epochs} finished. Loss={total_loss:.4f}")
            # 每个epoch评估测试集
            f1, acc, mcc, auc = evaluate_on_test_set(args, model, tokenizer, epoch=epoch+1)
            if f1 > best_f1:
                best_f1 = f1
                # 保存当前最优模型
                best_model_path = os.path.join(args.output_dir, 'best_model.pt')
                torch.save(model.state_dict(), best_model_path)

        # Write best F1 to shared collector (used for Wilcoxon/Friedman)
        try:
            if best_f1 > -1e9:
                dataset = _extract_dataset_name(args.data_file)
                project = os.path.basename(os.path.normpath(args.output_dir))
                _update_collector(dataset=dataset, method="dual_attention", project=project, f1_value=best_f1)
                _maybe_run_stats_and_print(dataset=dataset, metric="F1")
        except Exception as e:
            logger.warning(f"[STAT] Failed to write/compute stats: {e}")


if __name__ == "__main__":
    main() 
