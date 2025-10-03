import torch
import torch.nn as nn

class LeNetTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_classes=10, max_seq_len=300):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # LeNet uses 2D conv, so we treat (seq_len, embed_dim) as a 2D "image"
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2)  # (batch, 1, seq_len, embed_dim) -> (batch, 6, seq_len, embed_dim)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)  # (batch, 6, seq_len//2, embed_dim//2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)  # (batch, 16, ...)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        # Compute the output size after conv/pool
        seq_len_out = max_seq_len
        embed_dim_out = embed_dim
        seq_len_out = (seq_len_out + 2*2 - 5)//1 + 1  # conv1
        embed_dim_out = (embed_dim_out + 2*2 - 5)//1 + 1
        seq_len_out = seq_len_out // 2  # pool1
        embed_dim_out = embed_dim_out // 2
        seq_len_out = seq_len_out - 4  # conv2 (no padding)
        embed_dim_out = embed_dim_out - 4
        seq_len_out = seq_len_out // 2  # pool2
        embed_dim_out = embed_dim_out // 2
        self.flatten_dim = 16 * seq_len_out * embed_dim_out
        self.fc1 = nn.Linear(self.flatten_dim, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, input_ids, attention_mask=None):
        # input_ids: [batch, seq_len]
        x = self.embedding(input_ids)  # [batch, seq_len, embed_dim]
        x = x.unsqueeze(1)  # [batch, 1, seq_len, embed_dim]
        x = torch.tanh(self.conv1(x))  # [batch, 6, seq_len, embed_dim]
        x = self.pool1(x)              # [batch, 6, seq_len//2, embed_dim//2]
        x = torch.tanh(self.conv2(x))  # [batch, 16, ...]
        x = self.pool2(x)              # [batch, 16, ...]
        x = x.view(x.size(0), -1)      # flatten
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        logits = self.fc3(x)
        return logits



class CNNTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, num_classes=10, 
                 num_filters=100, filter_sizes=[3,4,5], 
                 dropout=0.5, l2_constraint=3.0, use_multichannel=True):
        """
        基于EMNLP2014181论文的CNN文本分类模型
        参数说明（对应论文设计）：
            - vocab_size: 词汇表大小（用于词向量初始化）
            - embed_dim: 词向量维度（论文用300维word2vec）
            - num_classes: 分类类别数（如情感分析为2类，TREC问题分类为6类）
            - num_filters: 每种卷积核的数量（论文中每种窗口对应100个）
            - filter_sizes: 卷积核窗口大小列表（论文用[3,4,5]，覆盖3/4/5个连续词）
            - dropout: Dropout比例（论文中p=0.5）
            - l2_constraint: L2权重约束阈值（论文中s=3.0）
            - use_multichannel: 是否使用双通道词向量（论文中静态+微调通道）
        """
        super().__init__()
        self.l2_constraint = l2_constraint
        self.use_multichannel = use_multichannel
        
        # 1. 词向量层（单/双通道，对应论文3.2和3.3节）
        embed_num = 2 if use_multichannel else 1  # 通道数：2=双通道，1=单通道
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0  # 忽略padding位置的词向量
        )
        # 若为双通道，初始化第二组词向量（与第一组相同，一组静态，一组可微调）
        if use_multichannel:
            self.embedding2 = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=embed_dim,
                padding_idx=0
            )
            # 初始化时让两组词向量参数一致（论文中均用word2vec初始化）
            self.embedding2.weight.data = self.embedding.weight.data.clone()
            # 静态通道固定参数（不参与微调）
            self.embedding2.weight.requires_grad = False
        
        # 2. 卷积层（多窗口大小，对应论文2.1节）
        # 输入通道数：embed_num（1或2），输出通道数：num_filters*len(filter_sizes)
        self.convs = nn.ModuleList([
            nn.Conv2d(
                in_channels=embed_num,
                out_channels=num_filters,
                kernel_size=(fs, embed_dim)  # (窗口大小, 词向量维度)：确保每个卷积核覆盖完整词向量
            ) for fs in filter_sizes
        ])
        
        # 3. 正则化层（Dropout，对应论文2.1节）
        self.dropout = nn.Dropout(dropout)
        
        # 4. 全连接层（对应论文2.1节）
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)
        
        # 5. 初始化词向量（若有预训练word2vec，可在此加载，对应论文3.2节）
    def load_pretrained_embeddings(self, pretrained_vecs):
        """加载预训练word2vec向量（论文中用1000亿Google News语料训练的向量）"""
        self.embedding.weight.data.copy_(torch.tensor(pretrained_vecs))
        if self.use_multichannel:
            self.embedding2.weight.data.copy_(torch.tensor(pretrained_vecs))
    
    def forward(self, input_ids, attention_mask=None):
        # 步骤1：生成词向量矩阵（处理单/双通道，对应论文图1）
        # input_ids: [batch, seq_len] → 词向量输出：[batch, seq_len, embed_dim]
        x1 = self.embedding(input_ids)
        if self.use_multichannel:
            x2 = self.embedding2(input_ids)
            # 拼接通道维度：[batch, 2, seq_len, embed_dim]（通道数=2）
            x = torch.stack([x1, x2], dim=1)
        else:
            # 单通道：[batch, 1, seq_len, embed_dim]（通道数=1）
            x = x1.unsqueeze(1)
        
        # 步骤2：应用Attention Mask（忽略padding位置，对应论文未明确但必要的优化）
        if attention_mask is not None:
            # attention_mask: [batch, seq_len] → 扩展为[batch, 1, seq_len, 1]，与x维度匹配
            mask = attention_mask.unsqueeze(1).unsqueeze(-1).float()
            x = x * mask  # padding位置的词向量置0
        
        # 步骤3：卷积+ReLU激活（论文中用ReLU，原LeNet的tanh替换，对应论文2.1节）
        # 每个卷积核输出：[batch, num_filters, seq_len - fs + 1, 1] → 压缩最后一维为[batch, num_filters, seq_len - fs + 1]
        x = [torch.relu(conv(x)).squeeze(-1) for conv in self.convs]
        
        # 步骤4：Max-over-time Pooling（论文核心池化方式，替换LeNet的AvgPool，对应论文2.1节）
        # 每个卷积结果池化后：[batch, num_filters]（取每个特征图的最大值，解决句子长度不固定）
        x = [torch.max(feature_map, dim=2)[0] for feature_map in x]
        
        # 步骤5：拼接所有卷积核的池化结果（[batch, num_filters * len(filter_sizes)]）
        x = torch.cat(x, dim=1)
        
        # 步骤6：Dropout正则化（对应论文2.1节）
        x = self.dropout(x)
        
        # 步骤7：全连接层输出logits（对应论文2.1节）
        logits = self.fc(x)
        
        # 步骤8：L2权重约束（训练时应用，防止权重过大，对应论文2.1节）
        if self.training:
            for param in self.fc.parameters():
                if param.grad is not None:
                    param_norm = param.data.norm(2)
                    if param_norm > self.l2_constraint:
                        param.data = param.data * self.l2_constraint / param_norm
        
        return logits