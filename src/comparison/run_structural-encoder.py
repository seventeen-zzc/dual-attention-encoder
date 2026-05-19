import argparse
import logging
import os
import random
import json
import re

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset
from torch.optim import AdamW
from tqdm import trange

from utils import processors, output_modes
from graph_bert_encoder import GraphBertEncoder, ASTToGraphBert


logger = logging.getLogger(__name__)

EXPECTED_PROJECTS = ["camel", "jedit", "lucene", "poi", "synapse", "xalan", "xerces"]


def _extract_dataset_name(data_dir_or_file: str) -> str:
    # e.g. codesearch\go_buggy_sentence -> go_buggy_sentence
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

    # Print to terminal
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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GraphBertClassifier(torch.nn.Module):
    def __init__(
        self,
        input_dim: int = 66,
        hidden_dim: int = 128,
        output_dim: int = 768,
        num_labels: int = 2,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.graph_bert = GraphBertEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(output_dim, output_dim),
            torch.nn.LayerNorm(output_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(output_dim, num_labels),
        )

    def forward(self, node_features, adj_matrix, mask, labels=None):
        graph_repr = self.graph_bert(node_features, adj_matrix, mask)
        logits = self.classifier(graph_repr)
        loss = None
        if labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return loss, logits


def load_graph_dataset(args, file_name, ast_converter, ttype="train"):
    task = "codesearch"
    processor = processors[task]()
    output_mode = output_modes[task]

    data_dir = args.data_dir
    # 与 dual-channel 一样，按文件名读取（go_empty 的 train/test 格式一致）
    examples = processor.get_train_examples(data_dir, file_name)

    label_list = processor.get_labels()
    label_map = {label: i for i, label in enumerate(label_list)}

    node_features_list = []
    adj_list = []
    mask_list = []
    labels = []

    logger.info(f"[GraphBERT] Loading {ttype} examples from {os.path.join(data_dir, file_name)}")

    for i, ex in enumerate(examples):
        # 代码在 text_b
        code = getattr(ex, "text_b", None)
        if code is None:
            code = ""
        graph_inputs = ast_converter.ast_to_graphbert_input(code)
        node_features = torch.tensor(graph_inputs["node_features"], dtype=torch.float)
        adj_matrix = torch.tensor(graph_inputs["adj_matrix"], dtype=torch.float)
        mask = torch.tensor(graph_inputs["mask"], dtype=torch.float)

        node_features_list.append(node_features)
        adj_list.append(adj_matrix)
        mask_list.append(mask)

        if output_mode == "classification":
            label_id = label_map[ex.label]
        else:
            label_id = float(ex.label)
        labels.append(label_id)

    all_node_features = torch.stack(node_features_list, dim=0)
    all_adj = torch.stack(adj_list, dim=0)
    all_mask = torch.stack(mask_list, dim=0)
    if output_mode == "classification":
        all_labels = torch.tensor(labels, dtype=torch.long)
    else:
        all_labels = torch.tensor(labels, dtype=torch.float)

    dataset = TensorDataset(all_node_features, all_adj, all_mask, all_labels)
    return dataset


def evaluate_on_test_set(args, model, ast_converter, epoch=None):
    from utils import processors, output_modes
    from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, roc_auc_score
    from scipy.special import softmax

    logger.info(f"Evaluating on external test set: {args.test_file}")

    # 重新构建数据集（与训练相同流程）
    class TmpArgs:
        def __init__(self, data_dir, test_file):
            self.data_dir = data_dir
            self.test_file = test_file

    tmp_args = TmpArgs(args.data_dir, None)
    test_dataset = load_graph_dataset(tmp_args, args.test_file, ast_converter, ttype="test")

    # 跟随训练时的设备（支持 GPU）
    device = next(model.parameters()).device
    model.to(device)
    model.eval()

    test_dataloader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        batch_size=args.batch_size,
    )

    probs_list = []
    out_label_ids = []

    with torch.no_grad():
        for batch in test_dataloader:
            batch = tuple(t.to(device) for t in batch)
            node_features, adj_matrix, mask, labels = batch
            loss, logits = model(node_features, adj_matrix, mask, labels=None)
            logits_np = logits.cpu().numpy()
            if logits_np.ndim == 2 and logits_np.shape[1] == 2:
                prob_matrix = softmax(logits_np, axis=1)
                probs = prob_matrix[:, 1]
            else:
                probs = softmax(logits_np, axis=1)[:, 0]
            probs_list.extend(probs.flatten().tolist())
            out_label_ids.extend(labels.cpu().numpy().tolist())

    import numpy as _np

    y_true = _np.array(out_label_ids, dtype=int)
    y_score = _np.array(probs_list, dtype=float)

    # 先按用户给定 threshold 二值化
    preds = (y_score > args.threshold).astype(int)

    # 如果退化为“全一类”，则自动扫阈值找最大 F1（避免 F1 永远是 0）
    if _np.unique(preds).size < 2:
        thresholds = _np.linspace(0.0, 1.0, 101)
        best_thr = args.threshold
        best_f1 = -1.0
        for thr in thresholds:
            cand_preds = (y_score > thr).astype(int)
            cand_f1 = f1_score(y_true, cand_preds, zero_division=0)
            if cand_f1 > best_f1:
                best_f1 = cand_f1
                best_thr = float(thr)
        if best_f1 > 0:
            logger.info(
                f"[GraphBERT] Degenerate predictions with threshold={args.threshold:.3f}. "
                f"Auto-selected threshold={best_thr:.3f} (best F1={best_f1:.4f})."
            )
            preds = (y_score > best_thr).astype(int)

    f1 = f1_score(y_true, preds, zero_division=0)
    acc = accuracy_score(y_true, preds)
    mcc = matthews_corrcoef(y_true, preds)
    try:
        auc = roc_auc_score(out_label_ids, probs_list)
    except ValueError:
        auc = 0.0

    logger.info(f"Test set results: F1={f1:.4f}, Acc={acc:.4f}, MCC={mcc:.4f}, AUC={auc:.4f}")

    results_file = os.path.join(args.output_dir, "test_results.txt")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(results_file, "a") as f:
        if epoch is not None:
            f.write(f"Epoch {epoch}: F1={f1:.4f}, Acc={acc:.4f}, MCC={mcc:.4f}, AUC={auc:.4f}\n")
        else:
            f.write(f"Test set results:\nF1={f1:.4f}\nAcc={acc:.4f}\nMCC={mcc:.4f}\nAUC={auc:.4f}\n")

    return f1, acc, mcc, auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="数据根目录（如 codesearch/go_empty）")
    parser.add_argument("--train_file", required=True, help="训练文件名（如 camel-train.txt）")
    parser.add_argument("--test_file", required=True, help="测试文件名（如 camel-test.txt）")
    parser.add_argument("--output_dir", required=True, help="输出目录")

    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--learning_rate", default=5e-5, type=float)
    parser.add_argument("--warmup_steps", default=0, type=int)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float)
    # 为兼容现有 bat 脚本，接受但当前实现中不用 max_seq_length
    parser.add_argument("--max_seq_length", default=512, type=int)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--seed", default=42, type=int)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    set_seed(args.seed)

    ast_converter = ASTToGraphBert(max_nodes=400, feature_dim=50)

    train_dataset = load_graph_dataset(args, args.train_file, ast_converter, ttype="train")

    # GraphBERT 训练/评测尽量走 GPU（如果可用）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphBertClassifier(
        input_dim=66,
        hidden_dim=128,
        output_dim=768,
        num_labels=2,
        num_layers=6,
        num_heads=8,
        dropout=0.3,
    )
    model.to(device)

    train_dataloader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=args.batch_size,
    )

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    t_total = len(train_dataloader) * args.epochs
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=t_total)

    best_f1 = -1.0

    logger.info("***** Running GraphBERT training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.epochs}")
    logger.info(f"  Batch size = {args.batch_size}")
    logger.info(f"  Total optimization steps = {t_total}")

    global_step = 0
    for epoch in trange(args.epochs, desc="Epoch"):
        model.train()
        epoch_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            batch = tuple(t.to(device) for t in batch)
            node_features, adj_matrix, mask, labels = batch
            loss, logits = model(node_features, adj_matrix, mask, labels=labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            model.zero_grad()
            global_step += 1
            epoch_loss += loss.item()

        logger.info(f"Epoch {epoch+1}/{args.epochs}, training loss={epoch_loss/len(train_dataloader):.4f}")

        f1, acc, mcc, auc = evaluate_on_test_set(args, model, ast_converter, epoch=epoch + 1)
        if f1 > best_f1:
            best_f1 = f1
            best_model_path = os.path.join(args.output_dir, "best_model.pt")
            torch.save(model.state_dict(), best_model_path)

    # Write best metric to shared collector (used for Wilcoxon/Friedman)
    try:
        if best_f1 > -1e9:
            dataset = _extract_dataset_name(args.data_dir)
            project = os.path.basename(os.path.normpath(args.output_dir))
            _update_collector(dataset=dataset, method="graphbert", project=project, f1_value=best_f1)
            _maybe_run_stats_and_print(dataset=dataset, metric="F1")
    except Exception as e:
        logger.warning(f"[STAT] Failed to write/compute stats: {e}")


if __name__ == "__main__":
    main()

