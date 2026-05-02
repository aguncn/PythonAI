from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from ch11.RagAgent import SYSTEM_PROMPT


# 定义工具
@tool
def get_weather(city: str) -> str:
    '''获取给定城市的当前天气信息。'''
    return f'It is always sunny in {city}!'

# 配置模型和系统提示
MODEL_NAME = 'deepseek'
SYSTEM_PROMPT = '你是一个专业且乐于助人的天气助理，只能使用提供的工具回答问题。'

agent = create_agent(
    model=MODEL_NAME,
    tools=[get_weather],
    system_prompt=SYSTEM_PROMPT
)

result = agent.invoke(
    {'messages': [{'role': 'user', 'content': '旧金山的天气怎么样？'}]}
)