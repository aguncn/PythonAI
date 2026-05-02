# 导入核心依赖（精简多智能体相关）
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

# ===================== 1. 快速构建专业化工具与智能体 =====================
# 1.1 产品专家智能体（仅RAG工具）
def build_product_expert():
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

    # 新版智能体构建
    class ProductContext(BaseModel): user_id: str = Field(default="user_001")

    class ProductResponse(BaseModel): product_info: str = Field(description="产品信息")

    return create_agent(
        model=model,
        system_prompt="你是产品专家，仅返回产品规格、价格信息，不额外扩展。",
        tools=[Tool(name="ProductKnowledgeRetrieval", func=rag_tool, description="查询产品信息")],
        context_schema=ProductContext,
        response_format=ToolStrategy(ProductResponse),
        checkpointer=None
    )


# 1.2 库存专家智能体（仅库存工具）
def build_inventory_expert():
    # 精简库存工具
    conn = sqlite3.connect("./multi_product_inventory.db")
    cursor = conn.cursor()
    cursor.execute(
        "CREATE TABLE IF NOT EXISTS product_inventory (product_id TEXT PRIMARY KEY, stock_quantity INTEGER, warehouse_location TEXT)")
    cursor.executemany("INSERT OR REPLACE INTO product_inventory VALUES (?, ?, ?)",
                       [("P001", 156, "北京"), ("P002", 238, "上海"), ("P003", 89, "广州")])
    conn.commit()
    conn.close()

    db = SQLDatabase.from_uri("sqlite:///./multi_product_inventory.db")

    def inventory_tool(query: str) -> str:
        product_ids = [p for p in ["P001", "P002", "P003"] if p in query]
        return db.run(
            f"SELECT * FROM product_inventory WHERE product_id IN ({','.join([f"'{p}'" for p in product_ids])})") if product_ids else "无库存信息"

    # 新版智能体构建
    class InventoryContext(BaseModel): user_id: str = Field(default="user_001")

    class InventoryResponse(BaseModel): inventory_info: str = Field(description="库存信息")

    return create_agent(
        model=model,
        system_prompt="你是库存专家，仅返回库存、仓库信息，不额外扩展。",
        tools=[Tool(name="ProductInventoryQuery", func=inventory_tool, description="查询库存信息")],
        context_schema=InventoryContext,
        response_format=ToolStrategy(InventoryResponse),
        checkpointer=None
    )


# 1.3 汇总协调专家智能体（无业务工具，仅汇总）
def build_summary_expert():
    class SummaryContext(BaseModel): user_id: str = Field(default="user_001")

    class SummaryResponse(BaseModel): final_answer: str = Field(description="整合后的完整回答")

    return create_agent(
        model=model,
        system_prompt="你是汇总专家，将传入的产品信息和库存信息整合为清晰、结构化的最终回答。",
        tools=[],
        context_schema=SummaryContext,
        response_format=ToolStrategy(SummaryResponse),
        checkpointer=None
    )


# ===================== 2. 初始化多智能体 + 协作调用 =====================
if __name__ == "__main__":
    # 初始化三个专业化智能体
    product_expert = build_product_expert()
    inventory_expert = build_inventory_expert()
    summary_expert = build_summary_expert()

    # 会话配置
    config = {"configurable": {"thread_id": "multi_agent_001"}}
    query = "P002无线耳机的价格、库存和仓库位置"

    # 步骤1：产品专家查询
    product_resp = product_expert.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config=config,
        context=type('ProductContext', (), {"user_id": "user_001"})()
    )
    product_info = product_resp["structured_response"].product_info

    # 步骤2：库存专家查询
    inventory_resp = inventory_expert.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config=config,
        context=type('InventoryContext', (), {"user_id": "user_001"})()
    )
    inventory_info = inventory_resp["structured_response"].inventory_info

    # 步骤3：汇总专家整合结果
    summary_resp = summary_expert.invoke(
        {"messages": [{"role": "user", "content": f"产品信息：{product_info}；库存信息：{inventory_info}"}]},
        config=config,
        context=type('SummaryContext', (), {"user_id": "user_001"})()
    )

    # 输出最终结果
    print("==================== 多智能体协作回答 ====================")
    print(summary_resp["structured_response"].final_answer)