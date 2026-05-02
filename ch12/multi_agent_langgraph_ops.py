from dotenv import load_dotenv
import json
import pandas as pd
from typing import Dict, List, Any, TypedDict, Optional
import os
import logging
from datetime import datetime
import jsonlines

# LangGraph/LangChain核心
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

# 生产级配置
load_dotenv()
siliconflow_api_key = os.getenv("SILICONFLOWS_API_KEY")
llm = ChatOpenAI(
    model_name="deepseek-ai/DeepSeek-V2.5",
    openai_api_key=siliconflow_api_key,
    openai_api_base="https://api.siliconflow.cn/v1",
    temperature=0.3
)

LOG_DIR = "./logs"
RESULT_DIR = "./results"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# 生产级日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{LOG_DIR}/fault_analysis_{datetime.now().strftime('%Y%m%d')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("FaultAnalysisSystem")


# -------------------------- 第一步：定义全局状态（支持多故障） --------------------------
class FaultAnalysisState(TypedDict):
    """生产级全局状态：支持多故障分类分析"""
    analysis_time: str  # 分析时间戳
    raw_data: Dict[str, Any]  # 全量原始数据（无过滤）
    fault_classification: str  # 故障分类结果（大模型自主识别）
    multi_fault_analysis: str  # 多故障根因分析结果
    retrieved_plans: str  # RAG检索预案
    multi_fault_plans: str  # 多故障预案生成结果


# -------------------------- 第二步：生产级数据加载器（容错+日志） --------------------------
class ProductionDataLoader:
    """生产级数据加载器：异常处理+日志记录+全量加载"""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.raw_data = self._safe_load_all_data()

    def _safe_load_json(self, file_path: str) -> Any:
        """安全加载JSON文件（异常处理）"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"JSON文件不存在：{file_path}")
            return {}
        except json.JSONDecodeError:
            logger.error(f"JSON文件格式错误：{file_path}")
            return {}

    def _safe_load_csv(self, file_path: str) -> List[Dict]:
        """安全加载CSV文件（异常处理）"""
        try:
            df = pd.read_csv(file_path)
            df["timestamp"] = df["timestamp"].astype(str)  # 统一时间格式
            return df.to_dict("records")
        except FileNotFoundError:
            logger.error(f"CSV文件不存在：{file_path}")
            return []
        except Exception as e:
            logger.error(f"加载CSV文件失败：{file_path}，错误：{str(e)}")
            return []

    def _safe_load_all_data(self) -> Dict[str, Any]:
        """全量加载所有数据（生产级容错）"""
        raw_data = {}
        # 加载各类数据（容错处理）
        raw_data["alerts"] = self._safe_load_json(f"{self.data_dir}/alerts.json")
        raw_data["api_metrics"] = self._safe_load_csv(f"{self.data_dir}/api_metrics.csv")
        raw_data["service_logs"] = self._safe_load_json(f"{self.data_dir}/service_logs.json")
        raw_data["host_metrics"] = self._safe_load_csv(f"{self.data_dir}/host_metrics.csv")
        raw_data["trace_data"] = self._safe_load_json(f"{self.data_dir}/trace_data.json")
        raw_data["cmdb_data"] = self._safe_load_json(f"{self.data_dir}/cmdb_data.json")
        raw_data["fault_plans"] = self._safe_load_json(f"{self.data_dir}/fault_plans.json")

        logger.info("全量原始数据加载完成，包含告警/指标/日志/CMDB/预案等维度")
        return raw_data

    def load_raw_data_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：加载全量原始数据"""
        analysis_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        return {
            "raw_data": self.raw_data,
            "analysis_time": analysis_time,
            "fault_classification": "",
            "multi_fault_analysis": "",
            "retrieved_plans": "",
            "multi_fault_plans": ""
        }



# -------------------------- 第三步：故障分类智能体（核心） --------------------------
class FaultClassificationAgent:
    """故障分类智能体：自主识别多故障类型"""

    def __init__(self, llm=None):
        self.llm = llm

    def classify_faults_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：自主分类多故障类型"""
        raw_data = state["raw_data"]
        analysis_time = state["analysis_time"]

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是证券金融行业的多故障分类专家，需完成以下任务：
1. 分析目标：从全量可观测数据中识别所有异常故障，排除正常数据；
2. 分类规则：
   - 按故障类型分类（如数据库故障、宿主机故障、K8s故障等）；
   - 每个故障需标注：故障ID、故障类型、关联trace_id、核心异常现象；
   - 排除正常数据（如INFO级无异常告警）；
3. 输出格式（结构化）：
   ### 多故障分类结果
   1. 故障ID：FAULT_001
      - 故障类型：删除数据库索引
      - 关联trace_id：TRACE_20260126_001
      - 核心异常现象：xxx
   2. 故障ID：FAULT_002
      - 故障类型：宿主机故障
      - 关联trace_id：TRACE_20260126_002
      - 核心异常现象：xxx
   ...
   ### 正常数据说明
   - 排除的正常数据：xxx"""),
            ("user", """请基于以下全量原始数据，自主识别并分类所有故障：
分析时间：{analysis_time}
原始数据：{raw_data}""")
        ])

        classify_chain = prompt | self.llm | StrOutputParser()
        classification_result = classify_chain.invoke({
            "analysis_time": analysis_time,
            "raw_data": json.dumps(raw_data, ensure_ascii=False, indent=2)
        })

        logger.info("多故障分类完成，识别出故障类型：%s", classification_result)
        return {
            "fault_classification": classification_result,
            "raw_data": raw_data,
            "analysis_time": analysis_time
        }


# -------------------------- 第四步：多故障根因分析智能体 --------------------------
class MultiFaultAnalysisAgent:
    """多故障根因分析智能体：针对每个故障单独分析根因"""

    def __init__(self, llm=None):
        self.llm = llm

    def analyze_multi_faults_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：多故障根因分析"""
        fault_classification = state["fault_classification"]
        raw_data = state["raw_data"]
        analysis_time = state["analysis_time"]

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是证券金融行业的多故障根因分析专家，需完成以下任务：
1. 分析目标：针对每个分类后的故障，单独分析根因、影响范围、证据链；
2. 分析规则：
   - 每个故障需独立分析，避免相互干扰；
   - 结合全量数据（日志/指标/CMDB）给出根因结论；
   - 输出需符合证券行业合规要求；
3. 输出格式（结构化）：
   ### 多故障根因分析结果
   1. 故障ID：FAULT_001（删除数据库索引）
      - 根因结论：xxx
      - 影响范围：xxx
      - 核心证据：xxx
   2. 故障ID：FAULT_002（宿主机故障）
      - 根因结论：xxx
      - 影响范围：xxx
      - 核心证据：xxx
   ..."""),
            ("user", """故障分类结果：{fault_classification}
全量原始数据：{raw_data}
分析时间：{analysis_time}
请分析每个故障的根因""")
        ])

        analysis_chain = prompt | self.llm | StrOutputParser()
        multi_fault_result = analysis_chain.invoke({
            "fault_classification": fault_classification,
            "raw_data": json.dumps(raw_data, ensure_ascii=False, indent=2),
            "analysis_time": analysis_time
        })

        logger.info("多故障根因分析完成")
        return {
            "multi_fault_analysis": multi_fault_result,
            "fault_classification": fault_classification,
            "raw_data": raw_data
        }


# -------------------------- 第五步：RAG预案检索+多故障预案生成 --------------------------
class MultiFaultPlanAgent:
    """多故障预案智能体：RAG检索+自主生成预案"""

    def __init__(self, llm=None, raw_fault_plans: List[Dict]=None):
        self.embedding = HuggingFaceEmbeddings(model_name="./all-MiniLM-L6-v2")
        self.vector_store = self._build_production_vector_store(raw_fault_plans)
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        self.llm = llm

    def _build_production_vector_store(self, fault_plans: List[Dict]) -> Chroma:
        """生产级向量库：持久化+容错"""
        try:
            documents = []
            for plan in fault_plans:
                doc_content = f"""故障类型：{plan['fault_type']}
故障场景：{plan['fault_scene']}
根因：{plan['root_cause']}
预案步骤：{chr(10).join(plan['pre_plan'])}
适配业务：证券金融核心系统"""
                doc = Document(page_content=doc_content, metadata={"fault_type": plan["fault_type"]})
                documents.append(doc)

            text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            split_docs = text_splitter.split_documents(documents)

            # 生产级向量库：持久化+指定集合名
            vector_store = Chroma.from_documents(
                documents=split_docs,
                embedding=self.embedding,
                persist_directory="./chroma_fault_plans_prod",
                collection_name="sec_fault_plans"
            )
            vector_store.persist()
            logger.info("生产级预案向量库构建完成")
            return vector_store
        except Exception as e:
            logger.error(f"构建向量库失败：{str(e)}")
            raise

    def retrieve_plans_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：RAG检索多故障预案"""
        multi_fault_analysis = state["multi_fault_analysis"]
        retrieved_docs = self.retriever.invoke(multi_fault_analysis)

        retrieved_plans = "### 检索到的故障预案：\n"
        if not retrieved_docs:
            retrieved_plans += "未检索到匹配预案，将基于证券行业最佳实践生成"
        else:
            for i, doc in enumerate(retrieved_docs, 1):
                retrieved_plans += f"\n{i}. {doc.page_content}\n"

        return {
            "retrieved_plans": retrieved_plans,
            "multi_fault_analysis": multi_fault_analysis
        }

    def generate_multi_plans_node(self, state: FaultAnalysisState) -> Dict[str, Any]:
        """LangGraph节点：生成多故障预案（无预案时自主生成）"""
        multi_fault_analysis = state["multi_fault_analysis"]
        retrieved_plans = state["retrieved_plans"]

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是证券金融行业的多故障预案生成专家，需完成以下任务：
1. 针对每个故障，生成独立的可落地预案；
2. 规则：
   - 有检索预案时，基于检索结果适配；无检索预案时，基于行业最佳实践生成；
   - 预案需符合证券行业合规要求（权限、低峰操作、数据安全）；
   - 每个预案包含：故障类型、核心步骤、验证要点、风险提示；
3. 输出格式（结构化）：
   ### 多故障预案推荐结果
   1. 故障类型：删除数据库索引
      - 核心预案步骤：xxx
      - 验证要点：xxx
      - 风险提示：xxx
   2. 故障类型：宿主机故障
      - 核心预案步骤：xxx
      - 验证要点：xxx
      - 风险提示：xxx
   3. 故障类型：K8s Pod异常（无检索预案）
      - 核心预案步骤：xxx
      - 验证要点：xxx
      - 风险提示：xxx"""),
            ("user", """多故障根因分析结果：{multi_fault_analysis}
检索到的预案：{retrieved_plans}
请生成每个故障的预案""")
        ])

        plan_chain = prompt | self.llm | StrOutputParser()
        multi_plan_result = plan_chain.invoke({
            "multi_fault_analysis": multi_fault_analysis,
            "retrieved_plans": retrieved_plans
        })

        # 生产级：持久化结果
        self._persist_result(multi_plan_result, state["analysis_time"])
        return {
            "multi_fault_plans": multi_plan_result
        }

    def _persist_result(self, result: str, analysis_time: str):
        """生产级：持久化分析结果"""
        result_file = f"{RESULT_DIR}/fault_analysis_result_{analysis_time.replace(' ', '_').replace(':', '')}.jsonl"
        with jsonlines.open(result_file, mode="w") as f:
            f.write({
                "analysis_time": analysis_time,
                "multi_fault_plans": result
            })
        logger.info(f"分析结果已持久化至：{result_file}")


# -------------------------- 第六步：生产级LangGraph工作流 --------------------------
def build_production_graph(
        data_loader: ProductionDataLoader,
        classify_agent: FaultClassificationAgent,
        analysis_agent: MultiFaultAnalysisAgent,
        plan_agent: MultiFaultPlanAgent
):
    """构建生产级LangGraph工作流"""
    graph_builder = StateGraph(FaultAnalysisState)

    # 添加生产级节点（含异常处理）
    graph_builder.add_node("load_raw_data", data_loader.load_raw_data_node)
    graph_builder.add_node("classify_faults", classify_agent.classify_faults_node)
    graph_builder.add_node("analyze_multi_faults", analysis_agent.analyze_multi_faults_node)
    graph_builder.add_node("retrieve_plans", plan_agent.retrieve_plans_node)
    graph_builder.add_node("generate_multi_plans", plan_agent.generate_multi_plans_node)

    # 定义流转逻辑
    graph_builder.set_entry_point("load_raw_data")
    graph_builder.add_edge("load_raw_data", "classify_faults")
    graph_builder.add_edge("classify_faults", "analyze_multi_faults")
    graph_builder.add_edge("analyze_multi_faults", "retrieve_plans")
    graph_builder.add_edge("retrieve_plans", "generate_multi_plans")
    graph_builder.add_edge("generate_multi_plans", END)

    # 生产级：添加异常捕获
    graph = graph_builder.compile()
    logger.info("生产级LangGraph工作流构建完成")
    return graph


# -------------------------- 第七步：生产级执行入口 --------------------------
def main():
    """生产级执行入口"""
    try:
        # 1. 初始化生产级组件
        data_loader = ProductionDataLoader(data_dir="./mock_data")
        classify_agent = FaultClassificationAgent(llm=llm)
        analysis_agent = MultiFaultAnalysisAgent(llm=llm)
        plan_agent = MultiFaultPlanAgent(llm=llm, raw_fault_plans=data_loader.raw_data["fault_plans"])

        # 2. 构建工作流
        fault_graph = build_production_graph(
            data_loader=data_loader,
            classify_agent=classify_agent,
            analysis_agent=analysis_agent,
            plan_agent=plan_agent
        )

        # 3. 执行全量分析（无过滤参数）
        input_state = {
            "analysis_time": "",
            "raw_data": {},
            "fault_classification": "",
            "multi_fault_analysis": "",
            "retrieved_plans": "",
            "multi_fault_plans": ""
        }
        result = fault_graph.invoke(input_state)

        # 4. 输出生产级结果
        print("=" * 80 + " 生产级多故障分析结果 " + "=" * 80)
        print("\n### 1. 故障分类结果：")
        print(result["fault_classification"])
        print("\n### 2. 多故障根因分析：")
        print(result["multi_fault_analysis"])
        print("\n### 3. 多故障预案推荐：")
        print(result["multi_fault_plans"])

        logger.info("生产级多故障分析流程执行完成")
    except Exception as e:
        logger.error(f"执行失败：{str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    main()