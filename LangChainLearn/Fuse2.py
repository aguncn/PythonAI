from langfuse.openai import OpenAI
from langfuse import Langfuse
import time
from dotenv import load_dotenv


from langfuse.openai import openai
import os

# 配置自定义 base URL
openai.base_url = "https://api.siliconflow.cn/v1"
openai.api_key = "sk-dcybxbklamwbisbuyxwhbbgymgqpnxnmfhpnuckfohtojgdd"

load_dotenv()

def story():
    return openai.chat.completions.create(
        model="deepseek-ai/DeepSeek-V2.5",
        messages=[{"role": "user", "content": "What is Langfuse?"}],
    ).choices[0].message.content


def main():
    return story()


main()