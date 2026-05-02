import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.chat_models import ChatOpenAI
from modelscope.models.multi_modal.guided_diffusion.unet import checkpoint


def get_weather(city: str):
    '''根据给定的城市名称获取天气'''
    return f'{city}一直是晴天！'

from langchain.agents.middleware import (
    wrap_model_call,
    ModelRequest,
    ModelResponse,
    dynamic_prompt
)

# 加载环境变量获取API Key
load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

# 配置DeepSeek LLM实例
chat_model = ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key=deepseek_api_key,
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.3
)

# 配置DeepSeek LLM实例
reason_model = ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key=deepseek_api_key,
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.3
)

@wrap_model_call
def dynamic_model_selection(request, handler):
    '''Choose model based on conversation complexity.'''
    messsage_count = len(request.state['messages'])
    if messsage_count > 5:
        model = reason_model
    else:
        model = chat_model
    request.model = model
    return handler(request)

from langchain.tools import tool

@tool('database', description='通过数据库中搜索数据')
def search_database(query, limit=10):
    return f'Found {limit} results for "{query}"'

@tool('calculator', description='Performs arithmethic calculation.')
def calc(expression):
    return str(eval(expression))

# 定义上下文结构，必须是TypeDict，LangChain1.0强制要求
class Context(TypedDict):
    user_role: str # 上下文字段：用户角色(expert/beginner/user)

# 动态提示生成函数
@dynamic_prompt
def user_role_prompt(request):
    # 从上下文获取用户角色（默认值：user）
    user_role = request.runtime.context.get('user_role', 'user')
    print(f'Generating prompt for user role: {user_role}')
    base_prompt = 'Your are a helpful assistant.'

    if user_role == 'expert':
        return f'{base_prompt} Provide technical details.'
    elif user_role == 'beginner':
        return f'{base_prompt} Explain with examples.no technical terms.'
    else:
        pass
    return base_prompt

agent = create_agent(
    model=chat_model,
    tools=[get_weather, search_database, calc],
    middleware=[user_role_prompt],
    system_prompt = 'Your are a helpful assistant.',
)

from langgraph.checkpoint.memory import InMemorySaver

for chunk in agent.stream(
        {'messages': [{'role': 'user', 'content': '搜索一下前5条数据？'}]},
        checkpoint_saver=InMemorySaver(),
        context={'user_role': 'expert'},
        stream_mode='updates',

):
    for step, data in chunk.items():
        print(f'step:{step}')
        print(f'content:{data["messages"][-1].content_blocks}')
        checkpoint_saver = InMemorySaver()

    # response = agent.invoke(
    #     {"messages": [{"role": "user", "content": "搜索一下前5条数据？"}]},
    #     checkpoint_saver=InMemorySaver(),
    #     context={"user_role": "beginner"}  # 切换为“新手视角”提示
    # )

    # print(response)
