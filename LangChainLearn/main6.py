import json
import pandas as pd
from typing import Dict, List, Any, TypedDict
import os
from langchain_openai import ChatOpenAI
# LangGraph核心
from langgraph.graph import StateGraph, END
# LangChain基础
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

# 加载环境变量
from dotenv import load_dotenv

load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
llm = ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key=deepseek_api_key,
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.3
)


# -------------------------- 第一步：定义全局状态（扩展关联分析字段） --------------------------
class FaultAnalysisState(TypedDict):
    """LangGraph全局状态：新增数据关联分析结果字段"""
    trace_id: str  # 故障追踪ID（可选，仅作为分析入口）
    raw_data: Dict[str, Any]  # 所有原始可观测/关联数据
    data_correlation: str  # 大模型自主分析的关联关系结果
    root_cause_analysis: str  # 根因分析结果
    retrieved_plans: str  # RAG检索预案
    plan_recommendation: str  # 最终预案推荐


# -------------------------- 第二步：原始数据加载器（仅加载，不做关联逻辑） --------------------------
class RawDataLoader:
    """原始数据加载器：仅加载所有数据，不做任何硬编码关联逻辑"""

    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        self.raw_data = self._load_all_raw_data()

    def _load_all_raw_data(self) -> Dict[str, Any]:
        """加载所有原始数据，返回结构化字典"""
        raw_data = {}
        # 1. 告警数据
        with open(f"{self.data_dir}/alerts.json", "r", encoding="utf-8") as f:
            raw_data["alerts"] = json.load(f)
        # 2. 接口指标（转JSON格式）
        api_metrics = pd.read_csv(f"{self.data_dir}/api_metrics.csv")
        api_metrics["timestamp"] = api_metrics["timestamp"].astype(str)
        raw_data["api_metrics"] = api_metrics.to_dict("records")
        # 3. 服务日志
        with open(f"{self.data_dir}/service_logs.json", "r", encoding="utf-8") as f:
            raw_data["service_logs"] = json.load(f)
        # 4. 主机指标（转JSON格式）
        host_metrics = pd.read_csv(f"{self.data_dir}/host_metrics.csv")
        host_metrics["timestamp"] = host_metrics["timestamp"].astype(str)
        raw_data["host_metrics"] = host_metrics.to_dict("records")
        # 5. 调用链数据
        with open(f"{self.data_dir}/trace_data.json", "r", encoding="utf-8") as f:
            raw_data["trace_data"] = json.load(f)
        # 6. CMDB关联数据
        with open(f"{self.data_dir}/cmdb_data.json", "r", encoding="utf-8") as f:
            raw_data["cmdb_data"] = json.load(f)
        # 7. 故障预案库
        with open(f"{self.data_dir}/fault_plans.json", "r", encoding="utf-8") as f:
            raw_data["fault_plans"] = json.load(f)
        return raw_data

    def load_raw_data_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：加载所有原始数据"""
        return {
            "raw_data": self.raw_data,
            "trace_id": state["trace_id"]  # 保留trace_id作为分析入口
        }


# -------------------------- 第三步：数据分析智能体（核心）- 大模型自主关联 --------------------------
class DataCorrelationAgent:
    """数据分析智能体：大模型自主识别数据关联关系"""

    def __init__(self, llm=None):
        self.llm = ChatOpenAI(
            model_name="deepseek-chat",
            openai_api_key=deepseek_api_key,
            openai_api_base="https://api.deepseek.com/v1",
            temperature=0.3)

    def correlation_analysis_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：自主分析数据关联关系"""
        trace_id = state["trace_id"]
        raw_data = state["raw_data"]

        # 核心Prompt：引导大模型自主识别关联关系
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是证券金融行业的IT数据关联分析专家，需完成以下任务：
1. 分析目标：基于trace_id={trace_id}，识别所有可观测数据、关联数据间的关联关系；
2. 关联维度：需识别的关联维度包括（但不限于）：
   - 时间关联：同一时间窗口内的异常数据
   - 实体关联：IP、service_id、cluster_id、trace_id、主机名、数据库表名等实体的映射关系
   - 业务关联：基于CMDB服务拓扑的服务依赖关系
   - 异常关联：正常数据与异常数据的对比关系
3. 输出格式（结构化）：
   ### 1. 核心关联实体映射
   - trace_id={trace_id}关联的实体：service_id列表、IP列表、集群ID、数据库表名等
   ### 2. 时间维度关联
   - 异常发生时间窗口：xxx - xxx
   - 该窗口内的所有异常数据（告警、日志、指标）
   - 正常对比时间窗口：xxx - xxx
   - 该窗口内的正常数据（用于对比）
   ### 3. 业务拓扑关联
   - 基于CMDB的服务依赖关系：xxx服务依赖xxx服务
   - 故障传播路径：从xxx实体（硬件/软件）传播到xxx业务
   ### 4. 关键异常线索
   - 直接指向故障根因的日志/告警/指标内容
   ### 5. 数据关联总结
   - 所有数据间的核心关联逻辑（用自然语言描述）"""),
            ("user", """请分析以下原始数据的关联关系，聚焦trace_id={trace_id}：
原始数据：{raw_data}""")
        ])

        # 构建分析链
        analysis_chain = prompt | self.llm | StrOutputParser()
        correlation_result = analysis_chain.invoke({
            "trace_id": trace_id,
            "raw_data": json.dumps(raw_data, ensure_ascii=False, indent=2)
        })

        return {
            "data_correlation": correlation_result,
            "trace_id": trace_id,
            "raw_data": raw_data  # 保留原始数据
        }


# -------------------------- 第四步：根因分析智能体（基于大模型关联结果） --------------------------
class RootCauseAnalysisAgent:
    """根因分析智能体：基于数据关联结果分析根因"""

    def __init__(self, llm=None):
        self.llm = ChatOpenAI(
            model_name="deepseek-chat",
            openai_api_key=deepseek_api_key,
            openai_api_base="https://api.deepseek.com/v1",
            temperature=0.3)

    def root_cause_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：根因分析"""
        trace_id = state["trace_id"]
        data_correlation = state["data_correlation"]

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是证券金融行业的故障根因分析专家，规则：
1. 基于数据关联分析结果，定位故障根本原因；
2. 输出需结合证券行业特性（核心交易、数据安全、合规要求）；
3. 输出格式：
   ### 故障现象总结
   - 核心异常表现（对比正常状态）
   ### 根本原因
   - 明确、可落地的故障根因（如：人工误操作删除数据库索引）
   ### 影响范围
   - 受影响的服务、集群、主机、业务环节
   ### 证据链
   - 支撑根因结论的关键数据证据（来自关联分析结果）"""),
            ("user", """请基于以下数据关联分析结果，分析trace_id={trace_id}的故障根因：
数据关联分析结果：{data_correlation}""")
        ])

        root_cause_chain = prompt | self.llm | StrOutputParser()
        root_cause_result = root_cause_chain.invoke({
            "trace_id": trace_id,
            "data_correlation": data_correlation
        })

        return {
            "root_cause_analysis": root_cause_result,
            "data_correlation": data_correlation  # 保留关联结果
        }


# -------------------------- 第五步：RAG预案推荐智能体（自主匹配） --------------------------
class PlanRecommendationAgent:
    """预案推荐智能体：RAG+大模型自主匹配"""

    def __init__(self, raw_fault_plans: List[Dict]):
        self.embedding = HuggingFaceEmbeddings(
            model_name="./all-MiniLM-L6-v2"
        )
        self.vector_store = self._build_vector_store(raw_fault_plans)
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 2})
        self.llm = ChatOpenAI(
            model_name="deepseek-chat",
            openai_api_key=deepseek_api_key,
            openai_api_base="https://api.deepseek.com/v1",
            temperature=0.3)

    def _build_vector_store(self, fault_plans: List[Dict]) -> Chroma:
        """构建预案向量库"""
        documents = []
        for plan in fault_plans:
            doc_content = f"""故障类型：{plan['fault_type']}
故障场景：{plan['fault_scene']}
根因：{plan['root_cause']}
预案步骤：{chr(10).join(plan['pre_plan'])}
适配业务：证券核心交易系统"""
            doc = Document(page_content=doc_content, metadata={"fault_type": plan["fault_type"]})
            documents.append(doc)

        text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        split_docs = text_splitter.split_documents(documents)

        vector_store = Chroma.from_documents(
            documents=split_docs,
            embedding=self.embedding,
            persist_directory="./chroma_fault_plans"
        )
        vector_store.persist()
        return vector_store

    def retrieve_plans_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：RAG检索预案"""
        root_cause_analysis = state["root_cause_analysis"]
        retrieved_docs = self.retriever.invoke(root_cause_analysis)

        retrieved_plans = "### 检索到的故障预案：\n"
        if not retrieved_docs:
            retrieved_plans += "未检索到匹配预案，请基于证券行业最佳实践生成预案"
        else:
            for i, doc in enumerate(retrieved_docs, 1):
                retrieved_plans += f"\n{i}. {doc.page_content}\n"

        return {
            "retrieved_plans": retrieved_plans,
            "root_cause_analysis": root_cause_analysis
        }

    def generate_plan_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：生成最终预案（大模型自主适配）"""
        root_cause_analysis = state["root_cause_analysis"]
        retrieved_plans = state["retrieved_plans"]

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是证券金融行业的故障预案推荐专家，规则：
1. 基于根因分析结果和检索到的预案，自主适配生成可落地的预案；
2. 若无检索预案，基于证券行业最佳实践生成；
3. 预案需符合证券行业合规要求（权限管控、业务低峰操作、数据安全）；
4. 输出格式：
   ### 匹配故障类型
   - xxx
   ### 核心预案步骤（按优先级）
   1. xxx（具体操作命令/步骤）
   2. xxx
   ### 验证要点
   - 验证预案生效的关键指标
   ### 风险提示（证券行业特有）
   - xxx"""),
            ("user", """根因分析结果：{root_cause_analysis}
检索到的预案：{retrieved_plans}
请生成最终的故障处理预案""")
        ])

        plan_chain = prompt | self.llm | StrOutputParser()
        plan_result = plan_chain.invoke({
            "root_cause_analysis": root_cause_analysis,
            "retrieved_plans": retrieved_plans
        })

        return {
            "plan_recommendation": plan_result
        }


# -------------------------- 第六步：构建LangGraph工作流 --------------------------
def build_fault_analysis_graph(
        raw_data_loader: RawDataLoader,
        correlation_agent: DataCorrelationAgent,
        root_cause_agent: RootCauseAnalysisAgent,
        plan_agent: PlanRecommendationAgent
):
    """构建LangGraph工作流"""
    # 1. 创建状态图
    graph_builder = StateGraph(FaultAnalysisState)

    # 2. 添加节点
    graph_builder.add_node("load_raw_data", raw_data_loader.load_raw_data_node)  # 加载原始数据
    graph_builder.add_node("data_correlation", correlation_agent.correlation_analysis_node)  # 数据关联分析
    graph_builder.add_node("root_cause_analysis", root_cause_agent.root_cause_node)  # 根因分析
    graph_builder.add_node("retrieve_plans", plan_agent.retrieve_plans_node)  # RAG检索预案
    graph_builder.add_node("generate_plan", plan_agent.generate_plan_node)  # 生成最终预案

    # 3. 定义流转逻辑
    graph_builder.set_entry_point("load_raw_data")
    graph_builder.add_edge("load_raw_data", "data_correlation")
    graph_builder.add_edge("data_correlation", "root_cause_analysis")
    graph_builder.add_edge("root_cause_analysis", "retrieve_plans")
    graph_builder.add_edge("retrieve_plans", "generate_plan")
    graph_builder.add_edge("generate_plan", END)

    # 4. 编译图
    graph = graph_builder.compile()
    return graph


# -------------------------- 第七步：执行系统 --------------------------
if __name__ == "__main__":
    # 1. 初始化组件
    os.makedirs("./data", exist_ok=True)
    raw_data_loader = RawDataLoader(data_dir="./data")
    correlation_agent = DataCorrelationAgent()
    root_cause_agent = RootCauseAnalysisAgent()
    plan_agent = PlanRecommendationAgent(raw_fault_plans=raw_data_loader.raw_data["fault_plans"])

    # 2. 构建LangGraph
    fault_graph = build_fault_analysis_graph(
        raw_data_loader=raw_data_loader,
        correlation_agent=correlation_agent,
        root_cause_agent=root_cause_agent,
        plan_agent=plan_agent
    )

    # 3. 执行分析（删除数据库索引场景）
    input_state = {
        "trace_id": "TRACE_20260126_001",
        "raw_data": {},
        "data_correlation": "",
        "root_cause_analysis": "",
        "retrieved_plans": "",
        "plan_recommendation": ""
    }

    # 执行并输出结果
    result = fault_graph.invoke(input_state)

    # 打印结果
    print("=" * 70 + " 多智能体故障分析结果 " + "=" * 70)
    print("\n### 1. 数据关联分析结果（大模型自主识别）：")
    print(result["data_correlation"])
    print("\n### 2. 故障根因分析：")
    print(result["root_cause_analysis"])
    print("\n### 3. 最终预案推荐：")
    print(result["plan_recommendation"])