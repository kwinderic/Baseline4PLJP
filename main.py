import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import CAIL2018Dataset, collate_fn
from model import LeNetTextClassifier,CNNTextClassifier
import time
from tqdm import tqdm

# 1. 数据集路径
train_jsonl_path = "./data/CAIL2018/train.jsonl"  # 路径与datasets.py一致
val_jsonl_path = "./data/CAIL2018/val.jsonl"  # 路径与datasets.py一致
test1_jsonl_path = "./data/CAIL2018/test_part1.jsonl"  # 路径与datasets.py一致
test2_jsonl_path = "./data/CAIL2018/test_part2.jsonl"  # 路径与datasets.py一致
local_vocab_path = "./vocab.txt"  # 路径与datasets.py一致
max_seq_len = 300
batch_size = 50
num_classes = 10  # 刑期区间类别数

# 2. 加载数据集（同一个文件作为train/val/test）
train_dataset = CAIL2018Dataset(jsonl_path=train_jsonl_path, local_vocab_path=local_vocab_path, max_seq_len=max_seq_len)
val_dataset = CAIL2018Dataset(jsonl_path=val_jsonl_path, local_vocab_path=local_vocab_path, max_seq_len=max_seq_len)
test1_dataset = CAIL2018Dataset(jsonl_path=test1_jsonl_path, local_vocab_path=local_vocab_path, max_seq_len=max_seq_len)
test2_dataset = CAIL2018Dataset(jsonl_path=test2_jsonl_path, local_vocab_path=local_vocab_path, max_seq_len=max_seq_len)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
test1_loader = DataLoader(test1_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
test2_loader = DataLoader(test2_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)


# 4. 获取词表大小
from transformers import BertTokenizer
tokenizer = BertTokenizer(
    vocab_file=local_vocab_path,
    do_lower_case=False,
    tokenize_chinese_chars=True
)
vocab_size = tokenizer.vocab_size

print(f"tokenizer:{tokenizer}")
# 5. 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"device:{device}")
# 6. 实例化模型
# model = LeNetTextClassifier(vocab_size=vocab_size, num_classes=num_classes, max_seq_len=max_seq_len)
model = CNNTextClassifier(vocab_size, embed_dim=300, num_classes=10, 
                 num_filters=100, filter_sizes=[3,4,5], 
                 dropout=0.5, l2_constraint=3.0, use_multichannel=False)
model = model.to(device)

print(f"model: {model}")
# 7. 损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 8. 训练循环
epochs = 100

# 可配置参数
PRINT_EVERY = 10  # 每多少个batch打印一次loss

for epoch in range(epochs):
    model.train()
    total_loss, total_correct, total = 0, 0, 0
    
    # 使用tqdm包装训练数据加载器
    train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
    
    for batch_idx, batch in enumerate(train_pbar):
        # 从batch中获取attention mask（假设键名为'attention_mask'）
        input_ids = batch["input_ids"].to(device)  # [batch, seq_len]
        attention_mask = batch["attention_mask"].to(device)  # [batch, seq_len]
        labels = batch["labels"].to(device)        # [batch]
        
        
        optimizer.zero_grad()
        # 将attention_mask传入模型
        logits = model(input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        # print(input_ids.shape)
        # print(labels.shape)
        # print(logits.shape)
        # 累积损失和准确率计算
        batch_size = input_ids.size(0)
        total_loss += loss.item() * batch_size
        
        preds = logits.argmax(dim=1)
        batch_correct = (preds == labels).sum().item()
        total_correct += batch_correct
        total += batch_size
        
        # 定期打印batch级别的loss
        if (batch_idx + 1) % PRINT_EVERY == 0:
            batch_acc = batch_correct / batch_size
            print(f"Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f} | Acc: {batch_acc:.4f}")
        
        # 更新进度条显示
        train_pbar.set_postfix({
            'avg_loss': total_loss / total,
            'avg_acc': total_correct / total
        })
    
    # 计算并打印 epoch 级别的训练指标
    avg_loss = total_loss / total
    acc = total_correct / total
    print(f"\nEpoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} | Train Acc: {acc:.4f}")

    # 验证过程
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0
    
    # 使用tqdm包装验证数据加载器
    val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
    
    with torch.no_grad():
        for batch in val_pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            # 传入attention_mask
            logits = model(input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            
            batch_size = input_ids.size(0)
            val_loss += loss.item() * batch_size
            
            preds = logits.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_total += batch_size
            
            # 更新验证进度条
            val_pbar.set_postfix({
                'avg_loss': val_loss / val_total,
                'avg_acc': val_correct / val_total
            })
    
    # 打印验证指标
    val_avg_loss = val_loss / val_total
    val_acc = val_correct / val_total
    print(f"Epoch {epoch+1}/{epochs} | Val Loss: {val_avg_loss:.4f} | Val Acc: {val_acc:.4f}\n")

    # 保存模型
    torch.save(model.state_dict(), f"./ckpts/model_{epoch+1}.pth")

# 测试集1评估
model.eval()
test_correct, test_total = 0, 0

test1_pbar = tqdm(test1_loader, desc="Testing [Test Set 1]")
with torch.no_grad():
    for batch in test1_pbar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        logits = model(input_ids, attention_mask=attention_mask)
        preds = logits.argmax(dim=1)
        
        test_correct += (preds == labels).sum().item()
        test_total += input_ids.size(0)
        
        test1_pbar.set_postfix({'acc': test_correct / test_total})

test_acc = test_correct / test_total
print(f"Test1 Accuracy: {test_acc:.4f}")

# 测试集2评估
model.eval()
test_correct, test_total = 0, 0

test2_pbar = tqdm(test2_loader, desc="Testing [Test Set 2]")
with torch.no_grad():
    for batch in test2_pbar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        logits = model(input_ids, attention_mask=attention_mask)
        preds = logits.argmax(dim=1)
        
        test_correct += (preds == labels).sum().item()
        test_total += input_ids.size(0)
        
        test2_pbar.set_postfix({'acc': test_correct / test_total})

test_acc = test_correct / test_total
print(f"Test2 Accuracy: {test_acc:.4f}")