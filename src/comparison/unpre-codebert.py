import argparse
import logging
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset
from transformers import RobertaConfig, RobertaTokenizer, RobertaForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import trange

from utils import processors, output_modes, convert_examples_to_features


logger = logging.getLogger(__name__)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(args, tokenizer, file_name, ttype="train"):
    """加载 codesearch/go_empty 下的单项目数据集"""
    task = "codesearch"
    processor = processors[task]()
    output_mode = output_modes[task]

    data_dir = args.data_dir
    # 和 dual-channel 的 load_examples 一样：不区分 train/test，
    # 直接按给定文件名读取（因为 go_empty 的 train/test 文件格式一致）
    examples = processor.get_train_examples(data_dir, file_name)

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
    # RoBERTa 的 type_vocab_size=1，只接受 0；这里统一用 0，避免 token_type_embeddings 越界
    all_token_type_ids = torch.zeros_like(all_input_ids, dtype=torch.long)
    if output_mode == "classification":
        all_labels = torch.tensor([f.label_id for f in features], dtype=torch.long)
    else:
        all_labels = torch.tensor([f.label_id for f in features], dtype=torch.float)

    dataset = TensorDataset(all_input_ids, all_attention_mask, all_token_type_ids, all_labels)
    return dataset


def load_text_and_labels(args, file_name):
    """
    加载原始文本（desc+code）和标签，用于传统机器学习模型（如随机森林）。
    """
    task = "codesearch"
    processor = processors[task]()
    data_dir = args.data_dir
    examples = processor.get_train_examples(data_dir, file_name)

    texts = []
    labels = []
    for ex in examples:
        # text_a: 描述 / 关键词, text_b: 代码
        ta = ex.text_a if getattr(ex, "text_a", None) else ""
        tb = ex.text_b if getattr(ex, "text_b", None) else ""
        texts.append((ta + " " + tb).strip())
        labels.append(int(ex.label))
    return texts, np.array(labels, dtype=np.int64)


def run_random_forest_baseline(args):
    """
    使用 TF-IDF + 随机森林作为与 CodeBERT 分开的传统基线模型。
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, roc_auc_score

    logger.info("===== Running RandomForest baseline (text TF-IDF only) =====")

    # 加载训练/测试文本和标签
    train_texts, train_labels = load_text_and_labels(args, args.train_file)
    test_texts, test_labels = load_text_and_labels(args, args.test_file)

    logger.info(f"RF baseline: train samples={len(train_texts)}, test samples={len(test_texts)}")

    # TF-IDF 特征
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b",
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    # 随机森林分类器
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=args.seed,
        class_weight="balanced",
    )
    rf.fit(X_train, train_labels)

    # 预测与评估
    probas = rf.predict_proba(X_test)[:, 1]
    preds = (probas > args.threshold).astype(int)

    f1 = f1_score(test_labels, preds)
    acc = accuracy_score(test_labels, preds)
    mcc = matthews_corrcoef(test_labels, preds)
    try:
        auc = roc_auc_score(test_labels, probas)
    except ValueError:
        auc = 0.0

    logger.info(f"[RF] Test set results: F1={f1:.4f}, Acc={acc:.4f}, MCC={mcc:.4f}, AUC={auc:.4f}")

    # 写入单独结果文件
    results_file = os.path.join(args.output_dir, "test_results_rf.txt")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(results_file, "a", encoding="utf-8") as f:
        f.write(f"RandomForest baseline:\nF1={f1:.4f}\nAcc={acc:.4f}\nMCC={mcc:.4f}\nAUC={auc:.4f}\n")

    return f1, acc, mcc, auc


def evaluate_on_test_set(args, model, tokenizer, epoch=None, device=None):
    """在外部测试集上评估模型，输出 F1/Acc/MCC/AUC 到 test_results.txt"""
    from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, roc_auc_score

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Evaluating on external test set: {args.test_file}")
    test_dataset = load_dataset(args, tokenizer, args.test_file, ttype="test")
    test_dataloader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        batch_size=args.batch_size,
    )

    model.to(device)
    model.eval()
    preds = []
    probs_list = []
    out_label_ids = []

    with torch.no_grad():
        for batch in test_dataloader:
            batch = tuple(t.to(device) for t in batch)
            input_ids, attention_mask, token_type_ids, labels = batch
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )
            loss, logits = outputs[:2]
            # logits: [batch, 2]
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            pred = (probs > args.threshold).astype(int)
            preds.extend(pred)
            probs_list.extend(probs.tolist())
            out_label_ids.extend(labels.detach().cpu().numpy().tolist())

    f1 = f1_score(out_label_ids, preds)
    acc = accuracy_score(out_label_ids, preds)
    mcc = matthews_corrcoef(out_label_ids, preds)
    try:
        auc = roc_auc_score(out_label_ids, probs_list)
    except ValueError:
        auc = 0.0

    logger.info(f"Test set results: F1={f1:.4f}, Acc={acc:.4f}, MCC={mcc:.4f}, AUC={auc:.4f}")
    results_file = os.path.join(args.output_dir, "test_results.txt")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(results_file, "a", encoding="utf-8") as f:
        if epoch is not None:
            f.write(f"Epoch {epoch}: F1={f1:.4f}, Acc={acc:.4f}, MCC={mcc:.4f}, AUC={auc:.4f}\n")
        else:
            f.write(f"Test set results:\nF1={f1:.4f}\nAcc={acc:.4f}\nMCC={mcc:.4f}\nAUC={auc:.4f}\n")

    return f1, acc, mcc, auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="数据目录，如 codesearch/go_empty")
    parser.add_argument("--train_file", required=True, help="训练文件名，例如 camel-train.txt")
    parser.add_argument("--test_file", required=True, help="测试文件名，例如 camel-test.txt")
    parser.add_argument("--model_name_or_path", default="hf_codebert_base", help="预训练 CodeBERT 路径")
    parser.add_argument("--output_dir", required=True, help="输出目录，例如 runs/CVPSC-CB/camel")

    parser.add_argument("--batch_size", default=8, type=int, help="批次大小")
    parser.add_argument("--epochs", default=10, type=int, help="训练轮数")
    parser.add_argument("--learning_rate", default=5e-5, type=float, help="学习率")
    parser.add_argument("--warmup_steps", default=0, type=int, help="预热步数")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="梯度裁剪")
    parser.add_argument("--weight_decay", default=0.0, type=float, help="权重衰减")
    parser.add_argument("--max_seq_length", default=512, type=int, help="最大序列长度")
    parser.add_argument("--threshold", default=0.5, type=float, help="二分类决策阈值")
    parser.add_argument("--run_rf_baseline", action="store_true", help="是否同时训练/评估随机森林基线模型")
    parser.add_argument("--only_rf_baseline", action="store_true", help="仅运行随机森林基线，不训练CodeBERT")
    parser.add_argument("--seed", default=42, type=int, help="随机种子")

    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    logger.info("Training args: %s", args)

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.only_rf_baseline:
        run_random_forest_baseline(args)
        return

    tokenizer = RobertaTokenizer.from_pretrained(args.model_name_or_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    train_dataset = load_dataset(args, tokenizer, args.train_file, ttype="train")

    # 训练设备：优先使用 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = RobertaConfig.from_pretrained(args.model_name_or_path, num_labels=2, local_files_only=True)
    model = RobertaForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        config=config,
        local_files_only=True,
    )
    model.to(device)

    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size)

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    t_total = len(train_dataloader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, t_total)

    logger.info("***** Running CodeBERT training *****")
    logger.info("  Num examples = %d", len(train_dataset))
    logger.info("  Num Epochs = %d", args.epochs)
    logger.info("  Batch size = %d", args.batch_size)
    logger.info("  Total optimization steps = %d", t_total)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            batch = tuple(t.to(device) for t in batch)
            input_ids, attention_mask, token_type_ids, labels = batch
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )
            loss = outputs[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            model.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_dataloader))
        logger.info(f"Epoch {epoch + 1}/{args.epochs}, training loss={avg_loss:.4f}")

        # 每个 epoch 结束后在外部测试集上评估，并追加一行到 test_results.txt（与训练同设备）
        evaluate_on_test_set(args, model, tokenizer, epoch=epoch + 1, device=device)

    # 训练完保存最好模型（这里简单保存最后一轮）
    best_model_path = os.path.join(args.output_dir, "best_model.pt")
    torch.save(model.state_dict(), best_model_path)
    logger.info("Saved model to %s", best_model_path)

    # 可选：训练/评估随机森林基线
    if args.run_rf_baseline:
        run_random_forest_baseline(args)


if __name__ == "__main__":
    main()

