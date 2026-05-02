from dotenv import load_dotenv
import os
from pydantic import BaseModel, Field
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain.agents.structured_output import ToolStrategy
from langchain.agents import create_agent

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

# ===================== 1. 本地嵌入模型 + 向量库构建 =====================
def build_rag_retriever():
    # 本地加载all-MiniLM-L6-v2
    model_path = "./all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_path  # 轻量级预训练嵌入模型，适合本地运行
    )
    # 加载CSV并构建FAISS
    loader = CSVLoader(file_path="./product_knowledge.csv", encoding="utf-8")
    docs = loader.load()
    retriever = FAISS.from_documents(docs, embeddings).as_retriever(search_kwargs={"k": 3})

    # 封装RAG工具
    def rag_tool(query: str) -> str:
        relevant_docs = retriever.invoke(query)
        documents = [result.page_content for result in relevant_docs]
        return "\n".join(documents)  # 将所有文档内容连接起来，作为生成回答的上下文

    return Tool(
        name="ProductKnowledgeRetrieval",
        func=rag_tool,
        description="查询产品规格、价格信息，用户问产品相关问题时调用"
    )
product_rag_tool = build_rag_retriever()

# ===================== 2. 定义结构化上下文和响应格式 =====================
class Context(BaseModel):
    """智能体运行上下文"""
    user_id: str = Field(default="default_user", description="唯一用户标识")

class ResponseFormat(BaseModel):
    """产品查询响应格式"""
    product_answer: str = Field(description="整理后的产品信息回答，语言简洁")

# ===================== 3. create_agent构建 =====================

# 系统Prompt（精简版）
SYSTEM_PROMPT = "你是产品咨询智能体，必须调用工具获取产品信息，整理成清晰回答返回。"

# 构建新版智能体（使用ToolStrategy）
agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=[product_rag_tool],
    context_schema=Context,
    response_format=ToolStrategy(ResponseFormat),
    checkpointer=None  # 简化配置，无需持久化会话状态
)

# ===================== 4. 新版invoke调用（带config会话配置） =====================
if __name__ == "__main__":
    # 会话配置（thread_id唯一标识会话，支持多轮）
    config = {"configurable": {"thread_id": "rag_agent_001"}}

    # 第一轮用户查询
    resp = agent.invoke(
        {"messages": [{"role": "user", "content": "介绍一下P002无线耳机的规格和价格"}]},
        config=config,
        context=Context(user_id="user_001")
    )

    # 输出结构化结果
    print("==================== RAG智能体回答 ====================")
    print(resp["structured_response"].product_answer)