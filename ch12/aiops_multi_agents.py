from langchain_core.tools import tool, Tool
from langchain_community.tools import StructuredTool
from typing import Optional
import os
import json
from typing import Dict, Any, List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage

# ==================== MCP工具函数 ====================
# 工具函数（与原逻辑一致，仅封装为LangChain Tool）
def get_observability_data(data_type: str = None) -> Dict[str, Any]:
    with open("observability_data.json", "r") as f:
        data = json.load(f)
    return {data_type: data[data_type]} if data_type and data_type in data else data

def get_relation_data(relation_type: str = None) -> Dict[str, Any]:
    with open("relation_data.json", "r") as f:
        data = json.load(f)
    return {relation_type: data[relation_type]} if relation_type and relation_type in data else data

def get_service_hierarchy(service_name: str) -> str:
    cmdb_data = get_relation_data("cmdb")["cmdb"]
    for item in cmdb_data:
        if item["service"] == service_name:
            hosts = item["hosts"]
            vm_host_data = get_relation_data("vm_host")["vm_host"]
            host_chain = [f"{vm['vm_ip']} → {vm['host_ip']}" for vm in vm_host_data if vm["vm_ip"] in hosts]
            return f"业务URL → {service_name} → Pod({','.join(item['pods'])}) → 虚拟机({'; '.join(host_chain)}) → 交换机(switch-001)"
    return f"未找到{service_name}的层次关系"

# 封装为LangChain 1.0+ 标准Tool列表
mcp_tools = [
    Tool(
        name="get_observability_data",
        func=get_observability_data,
        description="获取可观测数据，支持过滤类型：key_urls, api_metrics, service_logs, host_metrics, trace_data, alerts"
    ),
    Tool(
        name="get_relation_data",
        func=get_relation_data,
        description="获取关联数据，支持过滤类型：cmdb, ip_switch, vm_host, service_topology, ip_port"
    ),
    Tool(
        name="get_service_hierarchy",
        func=get_service_hierarchy,
        description="根据服务名称获取IT层次模型关系链，例如order-service"
    )
]

# 加载环境变量与大模型
load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
model = ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key=deepseek_api_key,
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.3
)

# 故障诊断Agent提示词（贴合SRE自顶向下分析逻辑）
diagnosis_system_prompt = """
    你是资深SRE故障诊断专家，严格遵循IT层次模型自顶向下排查故障：业务层→应用层→平台层→基础设施层。
    你的任务是：
    1. 调用工具获取关键URL、接口指标、日志等可观测数据，确定业务影响范围；
    2. 调用关联数据工具（CMDB/服务拓扑），追溯异常服务的依赖关系；
    3. 结合可观测数据与关联数据，定位故障根因，排除非相关因素；
    4. 输出根因分析结论时，必须包含**观测证据**和**层次关联逻辑**，禁止主观推断。
    """

# LangChain 1.0+ 统一创建智能体
diagnosis_agent = create_agent(
    model=model,
    tools=mcp_tools,
    system_prompt=diagnosis_system_prompt
)

# 预案推荐Agent提示词
plan_system_prompt = """
    你是SRE预案落地专家，结合故障根因分析结果和历史案例，生成**可执行**的处置预案。
    预案必须区分：
    - 临时应急措施（SRE 10分钟内可执行）；
    - 长期优化方案（开发+SRE协作，1-7天落地）；
    - 风险评估（操作影响范围、回滚方案）。
    """

# 预案推荐链（无需工具，直接LLM+Prompt）
plan_agent = plan_system_prompt | model

# 复用原RAG知识库构建逻辑（无API变更）
def rag_retrieval_agent(fault_phenomenon: str, retriever) -> str:
    """RAG检索Agent：根据故障现象匹配历史案例"""
    relevant_docs = retriever.get_relevant_documents(fault_phenomenon)
    if not relevant_docs:
        return "未检索到相似故障案例，需基于现有数据独立分析"
    return f"相似故障案例参考：\n{relevant_docs[0].page_content}"


class FaultAnalysisCoordinator:
    def __init__(self, fault_retriever):
        self.diagnosis_agent = diagnosis_agent  # 注入故障诊断Agent
        self.rag_retriever = fault_retriever  # 注入RAG检索器
        self.plan_agent = plan_agent  # 注入预案推荐Agent

    def run(self, fault_phenomenon: str) -> Dict[str, str]:
        """执行完整故障分析流程：诊断→检索→预案"""
        print(f"===== 故障分析启动：{fault_phenomenon} =====")

        # 步骤1：故障诊断（直接调用智能体，无需AgentExecutor）
        diagnosis_input = f"""
        请分析故障现象：{fault_phenomenon}
        要求：
        1. 调用工具获取可观测数据和关联数据；
        2. 结合IT层次模型自顶向下排查；
        3. 输出根因分析结论，包含观测证据和关联逻辑。
        """
        # LangChain 1.0+ 智能体直接invoke，返回包含output的字典
        diagnosis_result = self.diagnosis_agent.invoke({"input": diagnosis_input})
        root_cause = diagnosis_result["output"]
        print(f"\n===== 根因分析结果 =====\n{root_cause}")

        # 步骤2：RAG相似案例检索
        similar_cases = rag_retrieval_agent(fault_phenomenon, self.rag_retriever)
        print(f"\n===== 相似案例检索结果 =====\n{similar_cases}")

        # 步骤3：生成处置预案
        plan_result = self.plan_agent.invoke({
            "fault_phenomenon": fault_phenomenon,
            "root_cause": root_cause,
            "similar_cases": similar_cases
        })
        solution = plan_result.content
        print(f"\n===== 故障处置预案 =====\n{solution}")

        return {
            "fault_phenomenon": fault_phenomenon,
            "root_cause": root_cause,
            "similar_cases": similar_cases,
            "solution": solution
        }

# 初始化RAG检索器（复用原逻辑）
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

def build_fault_retriever():
    with open("fault_cases.json", "r") as f:
        cases = json.load(f)
    docs = [
        Document(
            page_content=f"故障现象：{case['fault_phenomenon']}\n根因：{case['root_cause']}\n观测特征：{case['observability_signs']}\n解决方案：{'; '.join(case['solution'])}",
            metadata={"fault_id": case['fault_id']}
        ) for case in cases
    ]
    text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    split_docs = text_splitter.split_documents(docs)
    return Chroma.from_documents(
        split_docs,
        OpenAIEmbeddings(model="text-embedding-3-small"),
        persist_directory="./chroma_fault_db"
    ).as_retriever(search_kwargs={"k": 1})

# 初始化协调器并测试
if __name__ == "__main__":
    # 构建RAG检索器
    fault_retriever = build_fault_retriever()
    # 初始化总协调器
    coordinator = FaultAnalysisCoordinator(fault_retriever)
    # 测试故障场景
    test_fault = "K8s pod部分状态不是ready"
    # 执行分析
    result = coordinator.run(test_fault)
    # 保存结果
    with open("fault_analysis_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print("\n✅ 故障分析完成，结果已保存至 fault_analysis_result.json")