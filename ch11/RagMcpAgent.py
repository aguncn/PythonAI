from dotenv import load_dotenv
import os
import sqlite3
from pydantic import BaseModel, Field
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_community.utilities import SQLDatabase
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
# ===================== 1. 复用RAG工具 + SQLite库存库 =====================
# 1.1 复用RAG工具
def get_rag_tool():
    # 本地加载all-MiniLM-L6-v2
    model_path = "./all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_path  # 轻量级预训练嵌入模型，适合本地运行
    )
    loader = CSVLoader(file_path="./product_knowledge.csv", encoding="utf-8")
    retriever = FAISS.from_documents(loader.load(), embeddings).as_retriever(search_kwargs={"k": 3})

    def rag_tool(query: str) -> str:
        relevant_docs = retriever.invoke(query)
        documents = [result.page_content for result in relevant_docs]
        return "\n".join(documents)

    return Tool(
            name="ProductKnowledgeRetrieval",
            func=rag_tool,
            description="查询产品规格、价格，产品相关问题调用"
        )


# 1.2 快速构建SQLite库存库 + 库存工具
def get_inventory_tool():
    # 创建并初始化SQLite
    conn = sqlite3.connect("./product_inventory.db")
    cursor = conn.cursor()
    cursor.execute(
        "CREATE TABLE IF NOT EXISTS product_inventory (product_id TEXT PRIMARY KEY, stock_quantity INTEGER, warehouse_location TEXT)")
    cursor.executemany("INSERT OR REPLACE INTO product_inventory VALUES (?, ?, ?)",
                       [("P001", 156, "北京"), ("P002", 238, "上海"), ("P003", 89, "广州")])
    conn.commit()
    conn.close()

    # 封装库存工具
    db = SQLDatabase.from_uri("sqlite:///./product_inventory.db")

    def inventory_tool(query: str) -> str:
        product_ids = [p for p in ["P001", "P002", "P003"] if p in query]
        if not product_ids:
            return "无相关库存信息"
        sql = f"SELECT * FROM product_inventory WHERE product_id IN ({','.join([f"'{p}'" for p in product_ids])})"
        return db.run(sql)

    return Tool(
        name="ProductInventoryQuery",
        func=inventory_tool,
        description="查询产品库存数量、仓库位置，库存相关问题调用"
    )


# 跨平台工具集
mcp_tools = [get_rag_tool(), get_inventory_tool()]


# ===================== 2. 定义结构化模型 =====================
class Context(BaseModel):
    """MCP智能体运行上下文"""
    user_id: str = Field(default="default_user", description="唯一用户标识")


class ResponseFormat(BaseModel):
    """跨平台查询响应格式"""
    comprehensive_answer: str = Field(description="整合产品和库存信息的完整回答")


# ===================== 3. create_agent构建MCP智能体 =====================
SYSTEM_PROMPT = "你是产品+库存综合咨询智能体，根据用户问题选择对应工具（可多选），整合结果返回清晰回答。"

mcp_agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=mcp_tools,
    context_schema=Context,
    response_format=ToolStrategy(ResponseFormat),
    checkpointer=None
)

# ===================== 4. 新版invoke调用验证跨平台能力 =====================
if __name__ == "__main__":
    # 会话配置
    config = {"configurable": {"thread_id": "mcp_agent_001"}}

    # 跨平台查询
    resp = mcp_agent.invoke(
        {"messages": [{"role": "user", "content": "查询P002无线耳机的价格和库存、仓库位置"}]},
        config=config,
        context=Context(user_id="user_001")
    )

    # 输出结果
    print("==================== MCP智能体回答 ====================")
    print(resp["structured_response"].comprehensive_answer)