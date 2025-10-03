# from transformers import BertModel, BertTokenizer

# local_vocab_path = "/gpfs-flash/hulab/lizhenghua/projects/PLJP/vocab.txt"
# print(local_vocab_path)
# # Load tokenizer and model
# tokenizer = BertTokenizer(
#     vocab_file=local_vocab_path,  # 手动指定本地词汇表路径
#     do_lower_case=False,          # 中文BERT无需小写（cased版本），若为英文uncased版本设为True
#     tokenize_chinese_chars=True   # 中文文本需开启：将连续中文字符拆分为单个字符（符合法律文本分词需求）
# )
# print(tokenizer)
# legal_fact = "广西壮族自治区桂林市秀峰区人民检察院指控：2016年4月27日凌晨1时许，被告人覃某某酒后驾驶一辆别克牌小轿车（车牌号：桂Ｃ×××××）行驶到桂林市秀峰区红岭路路段时，与横过马路的行人黄某发生碰撞，造成黄某受伤的交通事故，后被告人覃某某被到达现场的交通民警查获，经对其血液酒精浓度检测，其血液酒精浓度为97.64mg/100ml，已达到≥80mg/100ml醉酒后驾车标准。公诉机关提交了下列证据：血酒精浓度检测鉴定意见；现场勘验笔录、现场辨认笔录及照片；到案经过、血样提取登记表、行政强制措施凭证、行驶证及驾驶证复印件、交通事故责任认定书、户籍证明等书证；被告人覃某某的供述和辩解。公诉机关认为，被告人覃某某醉酒后在道路上驾驶机动车，其行为触犯了《中华人民共和国刑法》××××之规定，应当以××罪追究其刑事责任。"
# # 分词与编码（输出模型可处理的张量）
# encoded_result = tokenizer(
#     text=legal_fact,
#     max_length=300,        # 匹配法律文本长度（参考论文1-83表1：CAIL2018事实平均288.6词）
#     padding="max_length",  # 补全到固定长度
#     truncation=True,       # 截断过长文本
#     return_tensors="pt"    # 返回PyTorch张量（适配后续模型训练）
# )
# # 输出验证结果
# print("Token ID序列（input_ids）：")
# print(encoded_result["input_ids"])  # 形状：[1, 300]，对应论文1-65的嵌入序列输入格式
# print("\n注意力掩码（attention_mask）：")
# print(encoded_result["attention_mask"])  # 1表示有效Token，0表示填充Toke

# # 输出每个原文token及其对应的token id
# tokens = tokenizer.tokenize(legal_fact)
# token_ids = tokenizer.convert_tokens_to_ids(tokens)
# print("\n原文被分词为如下token及其对应的token id：")
# for token, tid in zip(tokens, token_ids):
#     print(f"{token}\t{tid}")

from gensim.models import KeyedVectors

# 加载模型（根据文件格式调整binary参数）
# 二进制文件（.bin）
model = KeyedVectors.load_word2vec_format("/gpfs-flash/hulab/lizhenghua/projects/PLJP/word2vec-GoogleNews-vectors/GoogleNews-vectors-negative300.bin.gz", binary=True)
# 文本文件（.txt）
# model = KeyedVectors.load_word2vec_format("tencent-ailab-embedding-zh-d100-v0.2.0.txt", binary=False, encoding="utf-8")

# 验证1：获取词向量
print("词向量维度：", model["电脑"].shape)  # 中文模型示例，输出 (300,)
# 验证2：查找相似词
print("相似词：", model.most_similar("优秀", topn=3))  # 输出前3个相似词及相似度