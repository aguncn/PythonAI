# 基础库
import torch
import torch.nn as nn
import math
# 数据加载
from torch.utils.data import Dataset, DataLoader

# ======================== 1. 扩展语料定义（50条） ========================
# 定义50条围绕"花花"的中文语料，覆盖四季、日常互动等场景，保证上下文依赖
corpus = [
    "从前有一只小猫咪，它喜欢在院子里晒太阳",
    "小猫咪的名字叫花花，它最喜欢吃小鱼干",
    "每天早上，花花都会跑到门口等主人喂它吃东西",
    "院子里有一棵大树，花花经常爬到树上看小鸟",
    "小鸟会唱歌，花花听着歌声就会打起瞌睡",
    "晚上的时候，花花会回到家里，躺在主人的床边睡觉",
    "花花是一只快乐的小猫咪，它的生活简单又美好",
    "春天来了，院子里的小草发芽了，花花喜欢在草地上打滚",
    "夏天的傍晚，主人会给花花扇扇子，花花会发出舒服的呼噜声",
    "秋天的落叶飘下来，花花会追着落叶跑，像追着小蝴蝶",
    "冬天的阳光很温暖，花花会缩成一团，趴在窗台上晒太阳",
    "花花有一个粉色的小窝，里面铺着软软的毯子，它很喜欢待在里面",
    "主人出门的时候，花花会坐在门口等，直到主人回来才肯离开",
    "花花会用小爪子拍主人的手，想要主人陪它玩逗猫棒",
    "逗猫棒上有彩色的羽毛，花花会跳起来抓，玩得不亦乐乎",
    "有时候花花会抓老鼠，虽然主人不让，但它还是会炫耀自己的战利品",
    "花花不喜欢洗澡，每次洗澡都会喵喵叫，洗完就赶紧舔干毛",
    "主人给花花买了新的猫抓板，它每天都会磨爪子，保护家具不被抓坏",
    "花花会喝主人杯子里的水，即使旁边有自己的水碗也不例外",
    "下雨天，花花会趴在窗边看雨滴，偶尔用爪子碰一下玻璃",
    "花花认识家里的每一个人，听到主人的声音就会跑过来",
    "有一次花花跑到院子外面，主人找了好久才把它找回来",
    "花花喜欢玩纸团，一个纸团就能让它玩上大半天",
    "主人给花花拍了很多照片，都存在手机里，当作珍贵的回忆",
    "花花会在主人看书的时候，趴在书上睡觉，挡住主人的视线",
    "早上花花会用头蹭主人的脸，叫主人起床吃早饭",
    "花花的毛是橘色的，摸起来软软的，像一团小绒球",
    "邻居家的小狗路过，花花会躲在树后面，偷偷看小狗",
    "花花会跳上桌子，偷喝主人泡的茶，虽然只喝一小口",
    "主人教花花握手，它很快就学会了，每次握手都会得到奖励",
    "花花的爪子很锋利，但是它从来不会用力抓主人，很懂事",
    "晚上睡觉的时候，花花会打呼噜，声音轻轻的，很可爱",
    "花花喜欢闻花香，院子里的月季花开放时，它会凑过去闻一闻",
    "有一次花花吃到了一口辣椒，辣得直吐舌头，再也不敢乱吃东西",
    "主人出差的时候，会把花花交给邻居照顾，花花会乖乖听话",
    "花花会追着自己的尾巴跑，转了一圈又一圈，直到头晕为止",
    "冬天的时候，花花会钻到主人的被窝里，和主人一起取暖",
    "花花的眼睛是黄色的，像两颗小小的琥珀，亮晶晶的",
    "主人给花花剪指甲的时候，它会很配合，一动不动地趴着",
    "花花会玩主人的鞋带，把鞋带扯来扯去，玩累了就睡觉",
    "院子里的蚂蚁搬家，花花会蹲在旁边看，看了好久都不腻",
    "花花会在主人做饭的时候，蹲在厨房门口，等着吃一点小鱼干",
    "有一次花花生病了，主人带它去看兽医，回来后细心照顾它",
    "花花康复后，变得更黏人了，总是跟在主人身后走来走去",
    "花花会跳上冰箱，偷偷看里面有没有好吃的，可惜太高够不到",
    "主人给花花买了猫爬架，它每天都会爬到最高处，俯瞰整个院子",
    "花花会模仿主人的动作，主人伸懒腰，它也跟着伸懒腰",
    "早上的露水沾在草叶上，花花会用舌头舔露水，甜甜的",
    "花花会和主人玩捉迷藏，躲在窗帘后面，等主人来找它",
    "主人唱歌的时候，花花会喵喵叫，好像在和主人一起合唱",
    "花花的小尾巴总是摇来摇去，开心的时候摇得更快",
    "总的来说，花花是一只幸福的小猫咪，被主人的爱包围着"
]

# ======================== 2. 数据预处理：文本→张量（模型可训练格式） ========================
# 2.1 构建字符级词汇表：将语料中所有唯一字符排序，建立字符→索引的映射
# 步骤1：收集所有唯一字符并排序（保证词汇表稳定）
chars = sorted(list(set(''.join(corpus))))
vocab_size = len(chars)  # 词汇表大小

# 步骤2：构建字符-索引映射（双向）
char2idx = {ch: i for i, ch in enumerate(chars)}  # 字符转索引
idx2char = {i: ch for i, ch in enumerate(chars)}  # 索引转字符

# 打印词汇表信息（验证）
print(f"词汇表大小：{vocab_size}")
print(f"字符-索引映射示例：{list(char2idx.items())[:5]}")

# 2.2 语料编码：将每个句子转换为索引序列（模型输入必须是数值）
# 将每个句子编码为索引序列
encoded_corpus = [[char2idx[ch] for ch in sentence] for sentence in corpus]

# 打印编码示例
print(f"原句：{corpus[0]}")
print(f"编码后：{encoded_corpus[0]}")


# 2.3 自定义数据集类：生成因果语言建模（CLM）的训练样本
class TextDataset(Dataset):
    """自定义文本数据集类：生成CLM任务的训练样本"""

    def __init__(self, encoded_corpus, seq_len=10):
        self.seq_len = seq_len  # 序列长度
        self.data = []  # 存储（输入序列，目标序列）

        # 步骤1：拼接所有编码后的序列为一个长序列
        all_tokens = []
        for sent in encoded_corpus:
            all_tokens.extend(sent)

        # 步骤2：滑动窗口生成样本
        # 例如：长序列为[0,1,2,3,4,5]，seq_len=3，则样本为：
        # 输入[0,1,2] → 目标[1,2,3]
        # 输入[1,2,3] → 目标[2,3,4]
        # 输入[2,3,4] → 目标[3,4,5]
        for i in range(len(all_tokens) - self.seq_len):
            input_seq = all_tokens[i:i + self.seq_len]
            target_seq = all_tokens[i + 1:i + self.seq_len + 1]
            self.data.append((torch.tensor(input_seq), torch.tensor(target_seq)))

    def __len__(self):
        """返回样本总数"""
        return len(self.data)

    def __getitem__(self, idx):
        """获取单个样本"""
        return self.data[idx]


# 2.4 构建数据加载器：批量加载、打乱数据，提升训练效率
# 超参数：序列长度（每个样本的token数）、批次大小（每次训练的样本数）
seq_len = 10  # 序列长度
batch_size = 2  # 批次大小

# 创建数据集
dataset = TextDataset(encoded_corpus, seq_len=seq_len)

# 创建数据加载器（打乱数据，批量返回）
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 验证数据加载器
for batch_idx, (inputs, targets) in enumerate(dataloader):
    print(f"批次{batch_idx+1}：")
    print(f"输入形状：{inputs.shape} → {inputs}")
    print(f"目标形状：{targets.shape} → {targets}")
    break  # 只打印第一个批次


# ======================== 3. 模型核心组件：Transformer Decoder架构 ========================
# 3.1 位置编码层：为序列注入位置信息（Transformer本身无时序感知能力）
class PositionalEncoding(nn.Module):
    """正弦余弦位置编码层"""

    def __init__(self, d_model, max_len=100):
        super().__init__()
        # d_model：编码维度（需与词嵌入维度一致）
        # max_len：最大序列长度（覆盖所有训练样本的长度）

        # 初始化位置编码矩阵：[max_len, d_model]
        pe = torch.zeros(max_len, d_model)

        # 生成位置索引：[max_len, 1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # 计算分母项：避免数值过大
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 偶数维度用正弦，奇数维度用余弦
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 将pe注册为缓冲区（不参与训练，仅作为常量）
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        前向传播：将位置编码加到输入向量上
        x: [seq_len, batch_size, d_model]
        """
        # 仅取与输入序列长度匹配的位置编码
        x = x + self.pe[:x.size(0), :]
        return x


# 3.2 掩码自注意力层：核心组件，让每个token仅关注自身及之前的token（因果性）
class SelfAttention(nn.Module):
    """多头掩码自注意力层"""

    def __init__(self, d_model, n_head):
        super().__init__()
        self.n_head = n_head  # 注意力头数
        self.d_model = d_model  # 输入/输出维度
        self.d_k = d_model // n_head  # 每个头的维度（需能被d_model整除）

        # 线性层：将输入映射为Q、K、V
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # 输出线性层：拼接多头后映射回d_model维度
        self.w_o = nn.Linear(d_model, d_model)

    def split_heads(self, x, batch_size):
        """
        将Q/K/V拆分为多头
        输入：[batch_size, seq_len, d_model]
        输出：[batch_size, n_head, seq_len, d_k]
        """
        x = x.view(batch_size, -1, self.n_head, self.d_k)
        return x.transpose(1, 2)  # 交换头维度和序列长度维度

    def forward(self, q, k, v, mask=None):
        """
        前向传播
        q/k/v: [batch_size, seq_len, d_model]
        mask: [seq_len, seq_len] → 后续掩码
        返回：注意力输出 + 注意力权重
        """
        batch_size = q.size(0)

        # 步骤1：线性变换得到Q、K、V
        q = self.w_q(q)
        k = self.w_k(k)
        v = self.w_v(v)

        # 步骤2：拆分多头
        q = self.split_heads(q, batch_size)  # [batch, n_head, seq_len, d_k]
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)

        # 步骤3：计算注意力分数 Q@K^T / sqrt(d_k)
        # K^T: [batch, n_head, d_k, seq_len]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        # attn_scores形状：[batch, n_head, seq_len, seq_len]

        # 步骤4：应用掩码（掩蔽未来token）
        if mask is not None:
            # 掩码为0的位置设为-∞，softmax后概率为0
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        # 步骤5：softmax归一化得到注意力权重
        attn_weights = torch.softmax(attn_scores, dim=-1)

        # 步骤6：加权求和V得到注意力输出
        attn_output = torch.matmul(attn_weights, v)  # [batch, n_head, seq_len, d_k]

        # 步骤7：合并多头
        attn_output = attn_output.transpose(1, 2).contiguous()  # [batch, seq_len, n_head, d_k]
        attn_output = attn_output.view(batch_size, -1, self.d_model)  # 拼接为[batch, seq_len, d_model]

        # 步骤8：输出线性层
        output = self.w_o(attn_output)

        return output, attn_weights


# 3.3 Transformer Decoder块：单Decoder层（注意力+前馈网络+残差/归一化）
class TransformerDecoderBlock(nn.Module):
    """单个Transformer Decoder块"""

    def __init__(self, d_model, n_head, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        # 掩码自注意力层
        self.self_attn = SelfAttention(d_model, n_head)

        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),  # 升维
            nn.ReLU(),  # 非线性激活
            nn.Linear(dim_feedforward, d_model)  # 降维
        )

        # 层归一化（稳定训练）
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Dropout（防止过拟合）
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        前向传播
        x: [batch_size, seq_len, d_model]
        mask: 后续掩码
        """
        # 第一步：掩码自注意力 + 残差连接 + 层归一化
        # 残差连接：x + 注意力输出（维度一致）
        attn_output, _ = self.self_attn(x, x, x, mask)  # Q=K=V=x（自注意力）
        x = self.norm1(x + self.dropout1(attn_output))  # Pre-LN结构（先归一化，后残差）

        # 第二步：前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))

        return x

# 3.4 完整MiniGPT模型（Decoder-only架构，GPT同款）
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_head=4, n_layers=2, max_len=100, dropout=0.1):
        # 初始化参数：vocab_size=词汇表大小，d_model=嵌入维度，n_head=注意力头数，n_layers=Decoder层数，max_len=最大序列长度，dropout=丢弃率
        super().__init__()
        # 词嵌入层：将离散索引映射为连续向量（[vocab_size, d_model]）
        self.embedding = nn.Embedding(vocab_size, d_model)
        # 位置编码层：注入位置信息
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        # Dropout层：词嵌入+位置编码后防止过拟合
        self.dropout = nn.Dropout(dropout)
        # 堆叠多个Decoder块（n_layers层）
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, n_head, dim_feedforward=d_model * 4, dropout=dropout)
            for _ in range(n_layers)
        ])
        # 输出层：将d_model维向量映射回词汇表维度（预测下一个token）
        self.fc_out = nn.Linear(d_model, vocab_size)

    def generate_square_subsequent_mask(self, seq_len):
        """
        生成后续掩码（核心：保证因果性，每个token仅能看前面的token）
        seq_len: 序列长度
        返回：掩码张量，形状[1, 1, seq_len, seq_len]（适配多头注意力广播）
        """
        # 生成下三角矩阵（True=可见，False=不可见）
        mask = (torch.triu(torch.ones(seq_len, seq_len)) == 1).transpose(0, 1)
        # 将不可见位置设为-inf，可见位置设为0（Softmax后-inf→0概率）
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        # 扩展维度：[1, 1, seq_len, seq_len]（适配[batch, n_head, seq_len, seq_len]的注意力分数）
        mask = mask.unsqueeze(0).unsqueeze(0)
        return mask

    def forward(self, x):
        """
        前向传播（训练阶段）
        x: 输入索引序列，形状[batch_size, seq_len]
        返回：预测logits，形状[batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = x.size()  # 获取批次大小和序列长度
        # 先加位置编码（维度[batch, seq_len, d_model]），再调整维度
        x = self.embedding(x)  # [batch, seq_len, d_model]
        # 生成位置编码：按batch维度广播（适配[batch, seq_len, d_model]）
        pe = self.pos_encoding.pe[:seq_len, :].unsqueeze(0).repeat(batch_size, 1, 1)
        x = x + pe  # 直接相加，维度匹配
        x = self.dropout(x)

        # 生成后续掩码并移到设备（CPU/GPU）
        mask = self.generate_square_subsequent_mask(seq_len).to(x.device)

        # 过所有Decoder块
        for layer in self.decoder_layers:
            x = layer(x, mask)

        # 输出层 → 预测每个token的概率logits
        logits = self.fc_out(x)

        return logits


# ======================== 4. 训练配置：超参数+训练函数 ========================
# 4.1 训练超参数（可根据硬件调整）
d_model = 128  # 嵌入维度（越大表达能力越强，显存占用越高）
n_head = 4  # 注意力头数（需能被d_model整除）
n_layers = 2  # Decoder层数（越多模型越复杂）
dropout = 0.1  # Dropout丢弃率（防止过拟合）

# 4.2 初始化模型并移到训练设备
model = MiniGPT(
    vocab_size=vocab_size,
    d_model=d_model,
    n_head=n_head,
    n_layers=n_layers,
    max_len=100,  # 设为100，覆盖生成时的max_gen_len=50
    dropout=dropout
)

# 打印模型结构
print("MiniGPT模型结构：")
print(model)

# 验证前向传播
dummy_input = torch.randint(0, vocab_size, (batch_size, seq_len))  # 随机输入
dummy_output = model(dummy_input)
print(f"\n输入形状：{dummy_input.shape}")
print(f"输出形状：{dummy_output.shape}")  # 应为[2, 10, vocab_size]

epochs = 100  # 训练轮数（扩展语料后增加轮数保证收敛）
lr = 5e-4  # 学习率（从1e-3降至5e-4，避免训练震荡）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 自动选择训练设备（优先GPU）
print(f"\n训练设备：{device}")
# 4.3 损失函数：交叉熵损失（适配分类任务，CLM核心损失）
model = model.to(device)

# 无需ignore_index，因为无padding token
criterion = nn.CrossEntropyLoss()

# 4.4 优化器：Adam（Transformer标配，收敛稳定）
optimizer = torch.optim.Adam(model.parameters(), lr=lr)


model_file_name = 'cg_llm_gpt.pth'
# 4.5 训练函数：实现模型训练循环
def train(model, dataloader, criterion, optimizer, epochs, device):
    """
    模型训练函数
    model: 待训练的MiniGPT模型
    dataloader: 训练数据加载器
    criterion: 损失函数
    optimizer: 优化器
    epochs: 训练轮数
    device: 训练设备（CPU/GPU）
    """
    model.train()  # 切换到训练模式（启用Dropout）
    total_steps = len(dataloader)  # 每轮训练的总步数（批次数量）

    for epoch in range(epochs):
        total_loss = 0.0  # 累计每轮的总损失

        for batch_idx, (inputs, targets) in enumerate(dataloader):
            # 将输入/目标张量移到训练设备（CPU/GPU）
            inputs = inputs.to(device)
            targets = targets.to(device)

            # 步骤1：前向传播 → 计算预测logits
            logits = model(inputs)  # logits形状：[batch, seq_len, vocab_size]

            # 步骤2：计算损失（调整维度适配CrossEntropyLoss）
            # CrossEntropyLoss要求输入：[batch*seq_len, vocab_size]，目标：[batch*seq_len]
            loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))

            # 步骤3：反向传播 + 梯度下降
            optimizer.zero_grad()  # 清空上一轮梯度（必须！否则梯度累积）
            loss.backward()  # 反向传播计算梯度
            optimizer.step()  # 更新模型参数

            # 累加损失（用于计算每轮平均损失）
            total_loss += loss.item()

        # 计算每轮的平均损失
        avg_loss = total_loss / total_steps

        # 每10轮打印一次损失（避免输出过多）
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Average Loss: {avg_loss:.4f}")

    print("训练完成！")


# ======================== 5. 启动模型训练 ========================
print("开始训练MiniGPT模型...")
# 因为我也训练完成，保存好了模型文件。
# 所以我注释了下面两行，
# 如果读者第一次运行，需要把以下这两行注释去除。
# 完成模型的训练和保存
# train(model, dataloader, criterion, optimizer, epochs, device)

# torch.save(model.state_dict(), model_file_name)
print('模型训练完成并保存')

# ======================== 6. 文本生成函数：验证模型效果 ========================
# 6.1 贪心采样生成（最简单的生成策略：每次选概率最大的token）
def generate_text(model, start_text, max_gen_len=50, device=device):
    """
    贪心采样生成文本
    model: 训练好的MiniGPT模型
    start_text: 起始文本（如"花花"）
    max_gen_len: 最大生成长度
    device: 推理设备（CPU/GPU）
    返回：生成的完整文本
    """
    model.eval()  # 切换到评估模式（禁用Dropout，保证结果稳定）

    # 步骤1：编码起始文本（过滤词汇表外的字符，避免索引错误）
    encoded = [char2idx[ch] for ch in start_text if ch in char2idx]
    # 容错：若起始文本无有效字符，抛出友好提示
    if not encoded:
        raise ValueError(f"起始文本'{start_text}'中无有效字符（不在词汇表中）")

    # 步骤2：转换为模型输入格式 → [1, seq_len]（batch_size=1）
    input_seq = torch.tensor(encoded).unsqueeze(0).to(device)

    # 步骤3：自回归生成（核心：逐token预测，拼接后继续）
    with torch.no_grad():  # 禁用梯度计算（加速推理+节省显存）
        for _ in range(max_gen_len):
            # 防止输入序列过长（超过位置编码的max_len）
            if input_seq.size(1) >= 100:
                break

            # 前向传播 → 预测logits
            logits = model(input_seq)  # logits形状：[1, seq_len, vocab_size]

            # 取最后一个token的logits（仅预测下一个token）
            next_token_logits = logits[:, -1, :]  # 形状：[1, vocab_size]

            # 贪心采样：选择概率最大的token索引
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)  # 形状：[1, 1]

            # 拼接新token到输入序列 → 作为下一轮的输入
            input_seq = torch.cat([input_seq, next_token], dim=1)

            # 终止条件：达到最大生成长度
            if input_seq.size(1) >= max_gen_len:
                break

    # 步骤4：解码为文本（索引→字符）
    generated_idx = input_seq.squeeze(0).cpu().numpy()  # 转为numpy数组（方便遍历）
    generated_text = ''.join([idx2char[idx] for idx in generated_idx])

    return generated_text


# 6.2 温度采样生成（提升多样性，避免贪心采样的重复问题）
def generate_text_temperature(model, start_text, max_gen_len=50, temperature=0.7, device=device):
    """
    温度采样生成文本（带随机性，更自然）
    model: 训练好的MiniGPT模型
    start_text: 起始文本
    max_gen_len: 最大生成长度
    temperature: 温度值（0→贪心，>1→更随机，<1→更保守）
    device: 推理设备
    返回：生成的完整文本
    """
    model.eval()  # 评估模式

    # 编码起始文本（过滤未知字符）
    encoded = [char2idx[ch] for ch in start_text if ch in char2idx]
    if not encoded:
        raise ValueError(f"起始文本'{start_text}'中无有效字符（不在词汇表中）")

    # 转换为模型输入格式
    input_seq = torch.tensor(encoded).unsqueeze(0).to(device)

    # 自回归生成
    with torch.no_grad():
        for _ in range(max_gen_len):
            if input_seq.size(1) >= 100:
                break

            # 前向传播
            logits = model(input_seq)
            # 取最后一个token的logits并调整温度（控制随机性）
            next_token_logits = logits[:, -1, :] / temperature
            # 计算概率分布
            next_token_probs = torch.softmax(next_token_logits, dim=-1)
            # 从概率分布中采样（替代贪心选择，增加多样性）
            next_token = torch.multinomial(next_token_probs, num_samples=1)
            # 拼接新token
            input_seq = torch.cat([input_seq, next_token], dim=1)

            if input_seq.size(1) >= max_gen_len:
                break

    # 解码为文本
    generated_idx = input_seq.squeeze(0).cpu().numpy()
    generated_text = ''.join([idx2char[idx] for idx in generated_idx])

    return generated_text


# ======================== 7. 测试文本生成：验证模型效果 ========================
model.load_state_dict(torch.load(model_file_name, map_location=torch.device('cpu')))
model.eval() # 推理模式
print("\n========== 文本生成测试 ==========")
# 测试1：贪心采样（稳定，可能重复）
start_text1 = "花花"
gen_text1 = generate_text(model, start_text1, max_gen_len=40)
print(f"起始文本：{start_text1}")
print(f"贪心采样生成：{gen_text1}")

# 测试2：温度采样（多样，更自然）
start_text2 = "花花"
gen_text2 = generate_text_temperature(model, start_text2, max_gen_len=40, temperature=0.9)
print(f"\n起始文本：{start_text2}")
print(f"温度采样生成：{gen_text2}")

# 测试3：自定义起始文本
start_text3 = "冬天的"
gen_text3 = generate_text(model, start_text3, max_gen_len=40)
print(f"\n起始文本：{start_text3}")
print(f"贪心采样生成：{gen_text3}")

# 测试3：自定义起始文本
start_text4 = "冬天的"
gen_text4 = generate_text_temperature(model, start_text3, max_gen_len=40)
print(f"\n起始文本：{start_text4}")
print(f"温度采样生成：{gen_text4}")