import tiktoken

# 加载GPT-4的ByteLevelBPE分词器
tokenizer = tiktoken.get_encoding("cl100k_base")


# 中文测试
chinese_text = "花花喜欢在院子里晒太阳"
chinese_ids = tokenizer.encode(chinese_text)
chinese = tokenizer.decode(chinese_ids)
print('tiktoken 中文ID:', chinese_ids)
print("tiktoken中文：", chinese)

# 英文测试
english_text = "Huahua is a cute orange cat"
english_ids = tokenizer.encode(english_text)
print('tiktoken 英文ID:', english_ids)
english = tokenizer.decode(english_ids)
print("tiktoken英文：", english)