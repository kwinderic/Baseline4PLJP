import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import CAIL2018Dataset, collate_fn  # 复用训练时的数据集类和collate函数
from model import CNNTextClassifier  # 导入你的CNN模型
from transformers import BertTokenizer
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import json
import os

# ========================== 1. 配置参数（需与训练时保持一致）==========================
class Config:
    def __init__(self):
        # 数据路径（与训练代码一致）
        self.test1_jsonl_path = "./data/CAIL2018/test_part1.jsonl"
        self.test2_jsonl_path = "./data/CAIL2018/test_part2.jsonl"
        self.local_vocab_path = "./vocab.txt"
        self.max_seq_len = 300  # 与训练时的序列长度一致
        self.batch_size = 50    # 推理阶段可适当调大（如128），但需匹配GPU内存
        
        # 模型参数（与训练时完全一致）
        self.vocab_size = None  # 后续通过tokenizer获取
        self.embed_dim = 300
        self.num_classes = 10   # 刑期区间类别数（与训练一致）
        self.num_filters = 100
        self.filter_sizes = [3, 4, 5]
        self.dropout = 0.5
        self.l2_constraint = 3.0
        self.use_multichannel = False
        
        # 推理配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_ckpt_path = "/gpfs-flash/hulab/lizhenghua/projects/PLJP/ckpts/model_2.pth"  # 训练好的最优模型权重路径
        self.result_save_path = "./infer_results"        # 推理结果保存路径
        os.makedirs(self.result_save_path, exist_ok=True)  # 创建结果保存目录

# ========================== 2. 工具函数：numpy类型转Python原生类型 ==========================
def numpy_to_python(obj):
    """
    将numpy类型（如int64、float64、ndarray）转换为Python原生类型：
    - numpy数组 → Python列表
    - numpy.int64 → Python int
    - numpy.float64 → Python float
    解决JSON序列化问题
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()  # numpy数组转列表
    elif isinstance(obj, np.integer):
        return int(obj)      # numpy整数转Python int
    elif isinstance(obj, np.floating):
        return float(obj)    # numpy浮点数转Python float
    elif isinstance(obj, dict):
        # 递归处理字典中的值
        return {k: numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        # 递归处理列表中的元素
        return [numpy_to_python(item) for item in obj]
    else:
        return obj  # 非numpy类型直接返回

# ========================== 3. 初始化工具与数据集 ==========================
def init_tokenizer_and_dataloader(config):
    """初始化Tokenizer和测试集DataLoader"""
    # 1. 初始化Tokenizer（与训练时一致）
    tokenizer = BertTokenizer(
        vocab_file=config.local_vocab_path,
        do_lower_case=False,
        tokenize_chinese_chars=True
    )
    config.vocab_size = tokenizer.vocab_size  # 赋值词表大小
    print(f"Tokenizer加载完成，词表大小：{config.vocab_size}")
    
    # 2. 加载测试集（shuffle=False，保证推理顺序稳定）
    test1_dataset = CAIL2018Dataset(
        jsonl_path=config.test1_jsonl_path,
        local_vocab_path=config.local_vocab_path,
        max_seq_len=config.max_seq_len
    )
    test2_dataset = CAIL2018Dataset(
        jsonl_path=config.test2_jsonl_path,
        local_vocab_path=config.local_vocab_path,
        max_seq_len=config.max_seq_len
    )
    
    # 3. 创建DataLoader
    test1_loader = DataLoader(
        test1_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    test2_loader = DataLoader(
        test2_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    print(f"测试集加载完成：test1={len(test1_dataset)}样本，test2={len(test2_dataset)}样本")
    return tokenizer, test1_loader, test2_loader

# ========================== 4. 初始化模型并加载权重 ==========================
def init_model(config):
    """初始化CNN模型并加载预训练权重"""
    model = CNNTextClassifier(
        vocab_size=config.vocab_size,
        embed_dim=config.embed_dim,
        num_classes=config.num_classes,
        num_filters=config.num_filters,
        filter_sizes=config.filter_sizes,
        dropout=config.dropout,
        l2_constraint=config.l2_constraint,
        use_multichannel=config.use_multichannel
    )
    # 加载训练好的权重
    if os.path.exists(config.model_ckpt_path):
        model.load_state_dict(torch.load(config.model_ckpt_path, map_location=config.device))
        print(f"成功加载模型权重：{config.model_ckpt_path}")
    else:
        raise FileNotFoundError(f"模型权重文件不存在：{config.model_ckpt_path}")
    
    # 移动模型到设备（CPU/GPU）并设置为评估模式
    model = model.to(config.device)
    model.eval()
    return model

# ========================== 5. 计算多分类指标（Acc、Ma-P、Ma-R、Ma-F） ==========================
def calculate_metrics(all_preds, all_labels, num_classes):
    """
    计算多分类任务的关键指标：
    - 修复：过滤样本数为0的类别，避免无意义0值影响宏指标
    - Accuracy：准确率
    - Macro-Precision（Ma-P）：仅对有真实样本的类别求精确率平均值
    - Macro-Recall（Ma-R）：仅对有真实样本的类别求召回率平均值
    - Macro-F1（Ma-F）：仅对有真实样本的类别求F1平均值
    """
    # 1. 计算混淆矩阵（行=真实标签，列=预测标签）
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    
    # 2. 计算每个类别的Precision、Recall、F1，并筛选有样本的类别
    class_metrics = []
    valid_classes = []  # 存储有真实样本的类别（support > 0）
    for cls in range(num_classes):
        # True Positive：预测为cls且真实为cls的样本数
        tp = cm[cls, cls]
        # False Positive：预测为cls但真实不为cls的样本数
        fp = cm[:, cls].sum() - tp
        # False Negative：真实为cls但预测不为cls的样本数
        fn = cm[cls, :].sum() - tp
        # 该类别的真实样本数（support）
        support = cm[cls, :].sum()
        
        # 处理分母为0的情况（避免除以0错误）
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        class_metrics.append({
            "class": cls,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support
        })
        
        # 仅保留真实样本数>0的类别（用于后续宏指标计算）
        if support > 0:
            valid_classes.append(class_metrics[-1])  # 添加当前类别的指标到有效列表
    
    # 3. 计算宏指标（仅基于有真实样本的类别）
    if len(valid_classes) == 0:
        # 极端情况：所有类别均无样本（理论上不会出现，避免报错）
        macro_precision = 0.0
        macro_recall = 0.0
        macro_f1 = 0.0
    else:
        # 仅对有效类别的指标求平均
        macro_precision = np.mean([m["precision"] for m in valid_classes])
        macro_recall = np.mean([m["recall"] for m in valid_classes])
        macro_f1 = np.mean([m["f1"] for m in valid_classes])
    
    # 4. 计算准确率（不受样本数为0类别影响）
    accuracy = np.sum(all_preds == all_labels) / len(all_labels) if len(all_labels) > 0 else 0.0
    
    # 5. 整理结果（转为Python原生类型，避免序列化问题）
    metrics_result = numpy_to_python({
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "class_details": class_metrics,  # 保留所有类别详情（含样本数0的类别）
        "valid_class_count": len(valid_classes),  # 新增：有效类别数（便于排查）
        "confusion_matrix": cm
    })
    return metrics_result

# ========================== 6. 测试集推理主函数 ==========================
def infer_test_set(model, test_loader, config, set_name="test1"):
    """
    对单个测试集进行推理，返回预测结果和指标
    :param set_name: 测试集名称（"test1"或"test2"）
    :return: metrics_result：指标结果，all_preds：所有预测标签，all_labels：所有真实标签
    """
    all_preds = []  # 保存所有样本的预测标签
    all_labels = [] # 保存所有样本的真实标签
    all_logits = [] # 可选：保存所有样本的logits（用于后续分析）
    
    # 推理过程（关闭梯度计算，加速并节省内存）
    with torch.no_grad():
        pbar = tqdm(test_loader, desc=f"Inferring [{set_name}]")
        for batch in pbar:
            # 提取batch数据并移动到设备
            input_ids = batch["input_ids"].to(config.device)
            attention_mask = batch["attention_mask"].to(config.device)
            labels = batch["labels"].to(config.device)
            
            # 模型前向传播（获取logits）
            logits = model(input_ids, attention_mask=attention_mask)
            
            # 计算预测标签（取logits最大的类别）
            preds = logits.argmax(dim=1)
            
            # 收集结果（转为CPU numpy数组后，再转Python列表，避免int64类型）
            all_preds.extend(preds.cpu().numpy().tolist())  # 直接转列表，避免numpy类型
            all_labels.extend(labels.cpu().numpy().tolist())
            all_logits.extend(logits.cpu().numpy().tolist())
            
            # 更新进度条（显示当前准确率）
            current_acc = np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_preds)
            pbar.set_postfix({"current_acc": f"{current_acc:.4f}"})
    
    # 计算指标（指标已通过numpy_to_python转为原生类型）
    metrics_result = calculate_metrics(
        all_preds=np.array(all_preds),
        all_labels=np.array(all_labels),
        num_classes=config.num_classes
    )
    
    # 准备保存的结果（所有numpy类型已提前处理）
    result_save = {
        "set_name": set_name,
        "total_samples": len(all_preds),
        "metrics": metrics_result,
        "all_preds": all_preds,  # 已为Python列表（int类型）
        "all_labels": all_labels, # 已为Python列表（int类型）
        "all_logits": all_logits  # 已为Python列表（float类型）
    }
    
    # 保存推理结果（此时所有数据均为Python原生类型，可正常序列化）
    save_path = os.path.join(config.result_save_path, f"{set_name}_results.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result_save, f, ensure_ascii=False, indent=2)
    print(f"\n{set_name}推理结果已保存至：{save_path}")
    
    # 打印关键指标（格式化输出，便于阅读）
    print(f"\n=== {set_name} 关键指标 ===")
    print(f"Accuracy（准确率）: {metrics_result['accuracy']:.4f}")
    print(f"Macro-Precision（宏精确率）: {metrics_result['macro_precision']:.4f}")
    print(f"Macro-Recall（宏召回率）: {metrics_result['macro_recall']:.4f}")
    print(f"Macro-F1（宏F1）: {metrics_result['macro_f1']:.4f}")
    
    # 可选：打印每个类别的详细指标
    print(f"\n=== {set_name} 各类别详细指标 ===")
    print(f"{'类别':<6} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'样本数':<6}")
    print("-" * 42)
    for cm in metrics_result["class_details"]:
        print(f"{cm['class']:<6} {cm['precision']:<10.4f} {cm['recall']:<10.4f} {cm['f1']:<10.4f} {cm['support']:<6}")
    
    return metrics_result, all_preds, all_labels

# ========================== 7. 主程序入口 ==========================
if __name__ == "__main__":
    # 1. 加载配置
    config = Config()
    print(f"推理配置：设备={config.device}，模型权重={config.model_ckpt_path}")
    
    # 2. 初始化Tokenizer和DataLoader
    tokenizer, test1_loader, test2_loader = init_tokenizer_and_dataloader(config)
    
    # 3. 初始化模型
    model = init_model(config)
    
    # 4. 对两个测试集分别推理
    print("\n" + "="*50)
    test1_metrics, test1_preds, test1_labels = infer_test_set(model, test1_loader, config, set_name="test1")
    
    print("\n" + "="*50)
    test2_metrics, test2_preds, test2_labels = infer_test_set(model, test2_loader, config, set_name="test2")
    
    # 5. 汇总两个测试集的平均指标（可选）
    avg_metrics = {
        "avg_accuracy": (test1_metrics["accuracy"] + test2_metrics["accuracy"]) / 2,
        "avg_macro_precision": (test1_metrics["macro_precision"] + test2_metrics["macro_precision"]) / 2,
        "avg_macro_recall": (test1_metrics["macro_recall"] + test2_metrics["macro_recall"]) / 2,
        "avg_macro_f1": (test1_metrics["macro_f1"] + test2_metrics["macro_f1"]) / 2
    }
    # 转换平均指标为Python原生类型（避免float64）
    avg_metrics = numpy_to_python(avg_metrics)
    
    print("\n" + "="*50)
    print("=== 两个测试集平均指标 ===")
    for key, val in avg_metrics.items():
        print(f"{key}: {val:.4f}")
    
    # 保存汇总指标
    avg_save_path = os.path.join(config.result_save_path, "avg_metrics.json")
    with open(avg_save_path, "w", encoding="utf-8") as f:
        json.dump(avg_metrics, f, ensure_ascii=False, indent=2)
    print(f"\n平均指标已保存至：{avg_save_path}")