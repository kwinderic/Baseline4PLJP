import json
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import BertTokenizer
from typing import List, Dict, Tuple

def get_pt_cls(months: float) -> int:
    """与原脚本一致的区间划分（严格大于阈值）。输入 months 为月数，输出10个区间类别（0-9）。
    对应论文1-101：“Prison terms are divided into non-overlapping intervals”（刑期划分为非重叠区间）
    """
    if months > 10 * 12:
        return 9  # 十年以上
    elif months > 7 * 12:
        return 8  # 七到十年
    elif months > 5 * 12:
        return 7  # 五到七年
    elif months > 3 * 12:
        return 6  # 三到五年
    elif months > 2 * 12:
        return 5  # 二到三年
    elif months > 1 * 12:
        return 4  # 一到两年
    elif months > 9:
        return 3  # 九个月到一年
    elif months > 6:
        return 2  # 六到九个月
    elif months > 0:
        return 1  # 六个月以下
    else:
        return 0  # 其他（如无刑期）

class CAIL2018Dataset(Dataset):
    def __init__(self, jsonl_path: str, local_vocab_path: str = "/gpfs-flash/hulab/lizhenghua/projects/PLJP/vocab.txt", max_seq_len: int = 300):
        """
        - max_seq_len: 文本最大序列长度（参考论文1-83表1：CAIL2018事实平均词长288.6，设为300）
        """
        self.data = self._load_jsonl(jsonl_path)
        
        self.tokenizer = BertTokenizer(
            vocab_file=local_vocab_path,  # 手动指定本地词汇表路径
            do_lower_case=False,          # 中文BERT无需小写（cased版本），若为英文uncased版本设为True
            tokenize_chinese_chars=True   # 中文文本需开启：将连续中文字符拆分为单个字符（符合法律文本分词需求）
        )
        self.max_seq_len = max_seq_len

    def _load_jsonl(self, path: str) -> List[Dict]:
        """加载JSONL文件，提取有效样本（需包含fact和meta字段，贴合论文1-85数据格式）"""
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line.strip())
                # 过滤无效样本（确保包含fact和meta的关键标签）
                if "fact" in sample and "meta" in sample:
                    meta = sample["meta"]
                    if all(k in meta for k in ["accusation", "relevant_articles", "imprisonment"]):
                        data.append(sample)
        return data

    def __getitem__(self, idx: int) -> Dict:

        sample = self.data[idx]
        fact = sample["fact"]
        meta = sample["meta"]
        imprisonment = meta["imprisonment"]
        return self._encode_sample(fact),get_pt_cls(imprisonment)
    
    def _encode_sample(self, fact: str) -> Dict:
        """编码单个样本，输出符合论文1-65、1-68的模型要求：
        - input_ids: 输入文本的token id序列（形状：[1, 300]，对应论文1-65的嵌入序列输入格式）
        - attention_mask: 注意力掩码（形状：[1, 300]，1表示有效Token，0表示填充Toke）
        """
        encoded_result = self.tokenizer(
            text=fact,
            max_length=self.max_seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return encoded_result

    def __len__(self) -> int:
        """返回数据集总样本数，符合论文1-94：“数据集划分基于样本数量”"""
        return len(self.data)

def collate_fn(batch: List[Tuple[Dict, int]]) -> Dict:
    """批量编码样本，输出符合论文1-65、1-68的模型要求：
    - input_ids: 输入文本的token id序列（形状：[batch, 300]）
    - attention_mask: 注意力掩码（形状：[batch, 300]）
    - term_label: 刑期标签（tensor，形状：[batch]）
    """
    # print("--------")
    # print(batch[0])
    # print("--------")
    # import time
    # time.sleep(20)

    # input_ids/attention_mask: [batch, 1, seq_len] -> [batch, seq_len]
    input_ids = torch.cat([item[0]["input_ids"] for item in batch], dim=0)
    attention_mask = torch.cat([item[0]["attention_mask"] for item in batch], dim=0)
    term_label = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": term_label}


# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
# # 1. 初始化数据集（替换为你的JSONL文件路径）
# jsonl_path = "/gpfs-flash/hulab/lizhenghua/projects/PLJP/data/ CAIL2018/train.jsonl"  # 用户提供的JSONL数据路径
# dataset = CAIL2018Dataset(jsonl_path=jsonl_path,max_seq_len=300)
# # 使用 DataLoader 组 batch，并将 batch 移动到 device 后打印形状
# train_dataloader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
# train_batch = next(iter(train_dataloader))
# train_batch = {k: v.to(device) for k, v in train_batch.items()}
# print(train_batch["input_ids"].shape)
# print(train_batch["attention_mask"].shape)
# print(train_batch["labels"].shape)

# print(train_batch["labels"])