# 先安装依赖：pip install langchain transformers torch accelerate
from langchain_huggingface.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# 加载GPT-2模型（典型的Decoder-Only模型）
model_name = "gpt2"  # 可替换为中文Decoder-Only模型，比如"uer/gpt2-chinese-cluecorpussmall"
# 加载tokenizer（分词器，把文字转为token）
tokenizer = AutoTokenizer.from_pretrained(model_name)
# 加载模型（CausalLM即因果语言模型，对应Decoder-Only）
model = AutoModelForCausalLM.from_pretrained(model_name)

# 创建生成管道
generate_pipeline = pipeline(
    "text-generation",  # 任务类型：文本生成
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=50,  # 生成的最大新token数
    temperature=0.7,    # 生成随机性：0越固定，1越随机
    pad_token_id=tokenizer.eos_token_id  # 填充token ID
)

# 用LangChain封装，方便后续调用（智能体开发会用到）
llm = HuggingFacePipeline(pipeline=generate_pipeline)

# 测试生成
if __name__ == "__main__":
    # 输入提示词（Prompt）
    prompt = "Python在AI领域的优势是"
    # 生成文本
    response = llm(prompt)
    # 输出结果
    print("输入提示词：", prompt)
    print("生成结果：", response)