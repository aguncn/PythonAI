import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence

# 1. 加载环境变量获取API Key
load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

# 2. 配置DeepSeek LLM实例
llm = ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key=deepseek_api_key,
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.3
)

# 3. 定义简单提示词模板（一句话常用问题）
prompt_template = PromptTemplate(
    input_variables=["question"],
    template="请用简洁易懂的语言回答以下问题：{question}"
)

# 4. 构建RunnableSequence链（两种方式，推荐管道语法 `|`，更简洁）
# 方式1：管道语法（LangChain 1.2+ 推荐，等价于RunnableSequence，代码更简洁）
runnable_chain = prompt_template | llm

# 方式2：显式创建RunnableSequence（兼容严谨场景，与管道语法功能一致）
# runnable_chain = RunnableSequence.from_chainable([prompt_template, llm])

# 5. 调用链并获取结果（一句话问题查询）
result = runnable_chain.invoke({"question": "如何快速入门LangChain框架？"})

# 6. 输出结果（新版返回AIMessage对象，通过.content提取核心内容）
print("模型回答：\n", result.content)