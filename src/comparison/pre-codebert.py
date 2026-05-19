import argparse
import logging
import os
import random
import copy

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset, random_split
from transformers import RobertaConfig, RobertaTokenizer, RobertaForSequenceClassification, get_linear_schedule_with_warmup

from utils import processors, output_modes, convert_examples_to_features

logger = logging.getLogger(__name__)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(args, tokenizer, file_name):
    """加载 codesearch 数据，转为模型输入"""
    task = "codesearch"
    processor = processors[task]()
    output_mode = output_modes[task]

    examples = processor.get_train_examples(args.data_dir, file_name)
    label_list = processor.get_labels()

    features = convert_examples_to_features(
        examples,
        label_list,
        args.max_seq_length,
        tokenizer,
        output_mode,
    )

    all_input_ids = torch.tensor([f.input_ids for f in features], dtype=torch.long)
    all_attention_mask = torch.tensor([f.input_mask for f in features], dtype=torch.long)
    all_token_type_ids = torch.zeros_like(all_input_ids, dtype=torch.long)
    if output_mode == "classification":
        all_labels = torch.tensor([f.label_id for f in features], dtype=torch.long)
    else:
        all_labels = torch.tensor([f.label_id for f in features], dtype=torch.float)

    return TensorDataset(all_input_ids, all_attention_mask, all_token_type_ids, all_labels)


def evaluate_dataset(args, model, tokenizer, dataset, threshold=None, search_threshold=False):
    from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, roc_auc_score
    from scipy.special import softmax

    dataloader = DataLoader(
        dataset,
        sampler=SequentialSampler(dataset),
        batch_size=args.batch_size,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    probs_list = []
    labels_list = []
    with torch.no_grad():
        for batch in dataloader:
            batch = tuple(t.to(device) for t in batch)
            input_ids, attention_mask, token_type_ids, labels = batch
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            logits = outputs.logits
            probs = softmax(logits.detach().cpu().numpy(), axis=1)[:, 1]
            probs_list.extend(probs.tolist())
            labels_list.extend(labels.detach().cpu().numpy().tolist())

    if search_threshold:
        # 在受限区间内搜索阈值，优先按MCC，且跳过单类预测阈值。
        best_primary = -1.0
        best_f1 = -1.0
        best_th = threshold if threshold is not None else args.threshold
        for th in np.arange(args.threshold_min, args.threshold_max + 1e-6, 0.01):
            cur_preds = (np.array(probs_list) > th).astype(int)
            pos_rate = float(cur_preds.mean())
            if pos_rate <= 0.0 or pos_rate >= 1.0:
                continue
            cur_f1 = f1_score(labels_list, cur_preds, zero_division=0)
            cur_mcc = matthews_corrcoef(labels_list, cur_preds)
            if args.threshold_metric == "mcc":
                primary = cur_mcc
            else:
                primary = cur_f1
            if (primary > best_primary) or (abs(primary - best_primary) < 1e-12 and cur_f1 > best_f1):
                best_primary = primary
                best_f1 = cur_f1
                best_th = float(th)
        threshold_to_use = best_th
    elif threshold is not None:
        threshold_to_use = threshold
    else:
        threshold_to_use = args.threshold

    preds = (np.array(probs_list) > threshold_to_use).astype(int).tolist()

    f1 = f1_score(labels_list, preds, zero_division=0)
    acc = accuracy_score(labels_list, preds)
    mcc = matthews_corrcoef(labels_list, preds)
    try:
        auc = roc_auc_score(labels_list, probs_list)
    except ValueError:
        auc = 0.0

    return {
        "f1": f1,
        "acc": acc,
        "mcc": mcc,
        "auc": auc,
        "threshold": float(threshold_to_use),
    }


def evaluate_on_test_set(args, model, tokenizer, threshold, epoch=None):
    metrics = evaluate_dataset(
        args=args,
        model=model,
        tokenizer=tokenizer,
        dataset=load_dataset(args, tokenizer, args.test_file),
        threshold=threshold,
        search_threshold=False,
    )

    logger.info(
        f"[Scratch CodeBERT] Test results: F1={metrics['f1']:.4f}, Acc={metrics['acc']:.4f}, MCC={metrics['mcc']:.4f}, "
        f"AUC={metrics['auc']:.4f}, Threshold={metrics['threshold']:.2f}"
    )

    os.makedirs(args.output_dir, exist_ok=True)
    results_file = os.path.join(args.output_dir, "test_results.txt")
    with open(results_file, "a", encoding="utf-8") as f:
        if epoch is not None:
            f.write(
                f"Epoch {epoch}: F1={metrics['f1']:.4f}, Acc={metrics['acc']:.4f}, MCC={metrics['mcc']:.4f}, "
                f"AUC={metrics['auc']:.4f}, Threshold={metrics['threshold']:.2f}\n"
            )
        else:
            f.write(
                f"Test set results:\nF1={metrics['f1']:.4f}\nAcc={metrics['acc']:.4f}\nMCC={metrics['mcc']:.4f}\n"
                f"AUC={metrics['auc']:.4f}\nThreshold={metrics['threshold']:.2f}\n"
            )

    return metrics["f1"], metrics["acc"], metrics["mcc"], metrics["auc"]


def build_scratch_config(tokenizer, args):
    """构建随机初始化的 RoBERTa 配置（不加载预训练权重）"""
    vocab_size = len(tokenizer)
    return RobertaConfig(
        vocab_size=vocab_size,
        num_labels=2,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        intermediate_size=args.intermediate_size,
        max_position_embeddings=args.max_seq_length + 2,
        type_vocab_size=1,
        hidden_dropout_prob=args.dropout,
        attention_probs_dropout_prob=args.dropout,
        pad_token_id=getattr(tokenizer, "pad_token_id", 1),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="数据目录，如 codesearch/go_empty")
    parser.add_argument("--train_file", required=True, help="训练文件名，如 camel-train.txt")
    parser.add_argument("--test_file", required=True, help="测试文件名，如 camel-test.txt")
    parser.add_argument("--tokenizer_name_or_path", default="hf_codebert_base", help="tokenizer 路径")
    parser.add_argument("--output_dir", required=True, help="输出目录")

    parser.add_argument("--batch_size", default=8, type=int, help="批次大小")
    parser.add_argument("--epochs", default=10, type=int, help="训练轮数")
    parser.add_argument("--learning_rate", default=5e-5, type=float, help="学习率")
    parser.add_argument("--warmup_steps", default=0, type=int, help="预热步数")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="梯度裁剪")
    parser.add_argument("--weight_decay", default=0.0, type=float, help="权重衰减")
    parser.add_argument("--max_seq_length", default=512, type=int, help="最大序列长度")
    parser.add_argument("--threshold", default=0.3, type=float, help="二分类阈值")
    parser.add_argument("--auto_threshold", action="store_true", help="是否自动搜索最佳阈值")
    parser.add_argument("--threshold_metric", default="mcc", choices=["mcc", "f1"], help="自动阈值搜索主目标")
    parser.add_argument("--threshold_min", default=0.20, type=float, help="自动阈值搜索最小值")
    parser.add_argument("--threshold_max", default=0.80, type=float, help="自动阈值搜索最大值")
    parser.add_argument("--val_ratio", default=0.1, type=float, help="训练集中验证集比例")
    parser.add_argument("--early_stop_patience", default=5, type=int, help="验证集早停容忍轮数")
    parser.add_argument("--use_class_weight", action="store_true", help="是否使用类别加权损失")
    parser.add_argument("--seed", default=42, type=int, help="随机种子")

    # 结构参数（scratch 时建议用 small 更容易收敛）
    parser.add_argument("--model_size", default="small", choices=["small", "base"], help="scratch 模型尺寸预设")
    parser.add_argument("--hidden_size", default=None, type=int, help="hidden size（不填则用 model_size 预设）")
    parser.add_argument("--num_hidden_layers", default=None, type=int, help="layer 数（不填则用 model_size 预设）")
    parser.add_argument("--num_attention_heads", default=None, type=int, help="head 数（不填则用 model_size 预设）")
    parser.add_argument("--intermediate_size", default=None, type=int, help="FFN 维度（不填则用 model_size 预设）")
    parser.add_argument("--dropout", default=0.1, type=float, help="dropout")

    args = parser.parse_args()

    # 应用结构预设（允许命令行显式覆盖）
    if args.model_size == "small":
        preset = {"hidden_size": 256, "num_hidden_layers": 4, "num_attention_heads": 4, "intermediate_size": 1024}
    else:
        preset = {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072}
    for k, v in preset.items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    logger.info("Scratch CodeBERT args: %s", args)

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = RobertaTokenizer.from_pretrained(args.tokenizer_name_or_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    full_train_dataset = load_dataset(args, tokenizer, args.train_file)
    val_size = max(1, int(len(full_train_dataset) * args.val_ratio))
    if val_size >= len(full_train_dataset):
        val_size = max(1, len(full_train_dataset) - 1)
    train_size = len(full_train_dataset) - val_size
    split_generator = torch.Generator().manual_seed(args.seed)
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size], generator=split_generator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    config = build_scratch_config(tokenizer, args)
    model = RobertaForSequenceClassification(config)  # 核心：随机初始化，不from_pretrained
    model.to(device)

    train_dataloader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=args.batch_size,
    )

    class_weights = None
    if args.use_class_weight:
        train_indices = torch.tensor(train_dataset.indices, dtype=torch.long)
        labels_np = full_train_dataset.tensors[3][train_indices].cpu().numpy()
        neg = max(1, int((labels_np == 0).sum()))
        pos = max(1, int((labels_np == 1).sum()))
        total = neg + pos
        # 与样本数成反比的权重
        class_weights = torch.tensor(
            [total / (2.0 * neg), total / (2.0 * pos)],
            device=device,
            dtype=torch.float,
        )
        logger.info("Using class weights: %s", class_weights.tolist())

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    t_total = len(train_dataloader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, t_total)

    logger.info("***** Running Scratch CodeBERT training *****")
    logger.info("  Num train examples = %d", len(train_dataset))
    logger.info("  Num val examples = %d", len(val_dataset))
    logger.info("  Num Epochs = %d", args.epochs)
    logger.info("  Batch size = %d", args.batch_size)
    logger.info("  Total optimization steps = %d", t_total)

    best_val_mcc = -1.0
    best_model_state = None
    best_threshold = args.threshold
    no_improve_epochs = 0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in train_dataloader:
            batch = tuple(t.to(device) for t in batch)
            input_ids, attention_mask, token_type_ids, labels = batch
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            logits = outputs.logits
            if class_weights is not None:
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=class_weights)
            else:
                loss = torch.nn.functional.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            model.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_dataloader))
        logger.info(f"Epoch {epoch + 1}/{args.epochs}, training loss={avg_loss:.4f}")
        val_metrics = evaluate_dataset(
            args=args,
            model=model,
            tokenizer=tokenizer,
            dataset=val_dataset,
            threshold=args.threshold,
            search_threshold=args.auto_threshold,
        )
        logger.info(
            "Validation: F1=%.4f, Acc=%.4f, MCC=%.4f, AUC=%.4f, Threshold=%.2f",
            val_metrics["f1"],
            val_metrics["acc"],
            val_metrics["mcc"],
            val_metrics["auc"],
            val_metrics["threshold"],
        )

        current_val_mcc = val_metrics["mcc"]
        if current_val_mcc > best_val_mcc:
            best_val_mcc = current_val_mcc
            best_model_state = copy.deepcopy(model.state_dict())
            best_threshold = val_metrics["threshold"]
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        evaluate_on_test_set(args, model, tokenizer, threshold=val_metrics["threshold"], epoch=epoch + 1)

        if no_improve_epochs >= args.early_stop_patience:
            logger.info(
                "Early stopping triggered at epoch %d (best val MCC=%.4f).",
                epoch + 1,
                best_val_mcc,
            )
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info("Loaded best model state with validation MCC=%.4f.", best_val_mcc)
        evaluate_on_test_set(args, model, tokenizer, threshold=best_threshold, epoch=None)

    model_path = os.path.join(args.output_dir, "scratch_model.pt")
    torch.save(model.state_dict(), model_path)
    logger.info("Saved scratch model to %s", model_path)


if __name__ == "__main__":
    main()

