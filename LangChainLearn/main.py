# langchain1.0版本技术学习
from http.client import responses

## 提示词模板
from langchain_core.prompts import PromptTemplate
template = PromptTemplate(
    input_variables=['product'],
    template='请写一篇写关{product}的产品介绍，包括功能、特点和适用场景。'
)

formatted_prompt = template.format(product='智能手表')
print(formatted_prompt)
"""

## 大模型封装
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI

# 加载环境变量获取API Key
load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

# 配置DeepSeek LLM实例
model = ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key=deepseek_api_key,
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.3
)

responses = model.invoke('如何用Python进行数据清洗？')
print(responses)
"""

# 记忆机制
from langchain_classic.memory import ConversationBufferMemory
memory = ConversationBufferMemory()
memory.save_context({'input':'你好'}, {'output':'你好，有什么可以帮助的吗？'})
memory.save_context({'input':'你是谁？'}, {'output':'我是一个AI助手。'})
print(memory.load_memory_variables({}))

# Agent构建

