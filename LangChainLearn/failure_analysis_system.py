import os
import json
from dotenv import load_dotenv
import datetime
from datetime import timedelta
from typing import TypedDict, Annotated, Sequence, Dict, Any, List
import operator
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.tools import Tool
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from data_loader import ObservabilityDataLoader

# ===================== 环境配置 =====================
load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
llm = ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key=deepseek_api_key,
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.3
)


# ===================== 数据加载初始化 =====================
# 加载文件化数据
loader = ObservabilityDataLoader()
metadata = loader.metadata
observability_data = loader.observability_data
failure_plans = loader.failure_plans
indexes = loader.indexes


# ===================== 通用化RAG知识库（支持动态更新） =====================
class UniversalFailurePlanRAG:
    """通用故障预案RAG知识库（支持增量更新、业务域过滤、金融场景适配）"""

    def __init__(self, failure_plans: List[Dict[str, Any]]):
        # 初始化嵌入模型（轻量高效，适合金融场景部署）
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},  # 支持GPU（替换为"cuda"）
            encode_kwargs={"normalize_embeddings": True}
        )
        # 文本分割器（适配中文故障预案格式）
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", "。", "；", "，", "、"]
        )
        # 构建初始向量库
        self.vector_store = self._build_vector_store(failure_plans)

    def _build_vector_store(self, failure_plans: List[Dict[str, Any]]) -> FAISS:
        """构建向量库（包含故障特征、类型、影响范围、金融合规字段）"""
        documents = []
        for plan in failure_plans:
            # 构建完整的预案文本（强化金融场景关键信息）
            plan_text = f"""
故障编码：{plan['failure_code']}
故障类型：{plan['failure_type']}
业务域：{plan['business_domain']}
严重级别：{plan['critical_level']}
故障特征：{chr(10).join(plan['failure_features'])}
影响范围：
- 直接影响：{plan['impact_scope']['direct_impact']}
- 间接影响：{plan['impact_scope']['indirect_impact']}
- 业务影响：{plan['impact_scope']['business_impact']}
- 合规风险：{plan.get('compliance_risk', '无明确合规风险')}
应急预案：{chr(10).join(plan['emergency_plan'])}
验证指标：{chr(10).join(plan['validation_metrics'])}
参考文档：{plan['reference_doc']}
            """.strip()

            # 分割长文本（避免单条预案过长导致检索精度下降）
            chunks = self.text_splitter.split_text(plan_text)
            for chunk in chunks:
                documents.append(Document(
                    page_content=chunk,
                    metadata={
                        "failure_code": plan['failure_code'],
                        "failure_type": plan['failure_type'],
                        "business_domain": plan['business_domain'],
                        "critical_level": plan['critical_level'],
                        "reference_doc": plan['reference_doc']
                    }
                ))

        return FAISS.from_documents(documents, self.embeddings)

    def retrieve_plans(self, query: str, business_domain: str = None, critical_level: str = None, k: int = 3) -> List[
        Document]:
        """检索相关预案（支持多条件过滤：业务域、严重级别）"""
        search_kwargs = {"k": k}
        filters = []

        # 按业务域过滤（如交易核心、核心数据库）
        if business_domain:
            filters.append(("business_domain", "==", business_domain))
        # 按严重级别过滤（如P0紧急故障）
        if critical_level:
            filters.append(("critical_level", "==", critical_level))

        # 组合过滤条件（FAISS支持元组格式过滤）
        if filters:
            search_kwargs["filter"] = filters

        retriever = self.vector_store.as_retriever(search_kwargs=search_kwargs)
        return retriever.get_relevant_documents(query)

    def add_plan(self, new_plan: Dict[str, Any]) -> None:
        """新增故障预案（支持动态扩展，无需重建向量库）"""
        # 校验新预案必填字段
        required_fields = ["failure_code", "failure_type", "business_domain", "critical_level",
                           "failure_features", "impact_scope", "emergency_plan", "validation_metrics", "reference_doc"]
        for field in required_fields:
            if field not in new_plan:
                raise ValueError(f"新增预案缺失必填字段：{field}")

        # 构建新预案文本
        plan_text = f"""
故障编码：{new_plan['failure_code']}
故障类型：{new_plan['failure_type']}
业务域：{new_plan['business_domain']}
严重级别：{new_plan['critical_level']}
故障特征：{chr(10).join(new_plan['failure_features'])}
影响范围：
- 直接影响：{new_plan['impact_scope']['direct_impact']}
- 间接影响：{new_plan['impact_scope']['indirect_impact']}
- 业务影响：{new_plan['impact_scope']['business_impact']}
- 合规风险：{new_plan.get('compliance_risk', '无明确合规风险')}
应急预案：{chr(10).join(new_plan['emergency_plan'])}
验证指标：{chr(10).join(new_plan['validation_metrics'])}
参考文档：{new_plan['reference_doc']}
        """.strip()

        # 分割并添加到向量库
        chunks = self.text_splitter.split_text(plan_text)
        documents = [Document(
            page_content=chunk,
            metadata={
                "failure_code": new_plan['failure_code'],
                "failure_type": new_plan['failure_type'],
                "business_domain": new_plan['business_domain'],
                "critical_level": new_plan['critical_level'],
                "reference_doc": new_plan['reference_doc']
            }
        ) for chunk in chunks]

        self.vector_store.add_documents(documents)
        print(f"✅ 新增故障预案成功：{new_plan['failure_type']}（编码：{new_plan['failure_code']}）")

    def save_vector_store(self, save_path: str = "failure_plan_rag") -> None:
        """保存向量库（支持持久化，避免重复构建）"""
        self.vector_store.save_local(save_path)
        print(f"✅ 向量库已保存至：{save_path}")

    @classmethod
    def load_vector_store(cls, load_path: str = "failure_plan_rag",
                          failure_plans: List[Dict[str, Any]] = None) -> "UniversalFailurePlanRAG":
        """加载已保存的向量库（快速恢复）"""
        instance = cls(failure_plans or [])  # 空预案初始化，后续加载已保存向量库
        instance.vector_store = FAISS.load_local(
            load_path,
            embeddings=instance.embeddings,
            allow_dangerous_deserialization=True  # 生产环境需谨慎，建议配合校验
        )
        print(f"✅ 已从{load_path}加载向量库")
        return instance


# 初始化RAG知识库（支持动态扩展和持久化）
rag = UniversalFailurePlanRAG(failure_plans)


# 保存向量库（首次构建后执行，后续可通过load_vector_store快速加载）
# rag.save_vector_store()

# ===================== 工具定义（通用化+金融场景适配） =====================
def retrieve_related_data_by_trace_id(trace_id: str) -> str:
    """
    工具：通过trace_id查询全链路关联数据
    输出包含：关联的服务日志、调用链信息、告警数据（证券场景核心关联维度）
    """
    if not trace_id or not trace_id.startswith("TRACE-"):
        return "错误：无效的trace_id格式，需以'TRACE-'开头"

    related_data = loader.get_data_by_trace_id(trace_id)
    if not related_data:
        return f"未查询到trace_id={trace_id}的关联数据"

    # 格式化输出（突出金融场景关键信息：交易接口、风控校验、数据库操作）
    formatted_data = {
        "trace_id": trace_id,
        "关联日志数": len(related_data.get("logs", [])),
        "关联调用链数": len(related_data.get("traces", [])),
        "关联告警数": len(related_data.get("alerts", [])),
        "关键信息摘要": {
            "涉及服务": list({log["service_name"] for log in related_data.get("logs", [])}),
            "错误日志": [log["content"] for log in related_data.get("logs", []) if log["log_level"] == "ERROR"],
            "调用链状态": set(trace["status"] for trace in related_data.get("traces", []))
        }
    }
    return json.dumps(formatted_data, ensure_ascii=False, indent=2)


def retrieve_related_data_by_service_id(service_id: str) -> str:
    """
    工具：通过service_id查询服务关联数据
    输出包含：URL指标、接口黄金指标、服务日志、告警（证券服务核心观测维度）
    """
    if not service_id or not service_id.startswith("S"):
        return "错误：无效的service_id格式，需以'S'开头（如S001）"

    related_data = loader.get_data_by_service_id(service_id)
    if not any(related_data.values()):
        return f"未查询到service_id={service_id}的关联数据"

    # 提取金融场景关键指标（响应时间、成功率、错误率）
    interface_metrics = related_data.get("interface_metrics", [])
    key_metrics = []
    for metric in interface_metrics:
        # 提取最近一个时间窗口的指标值
        latest_latency = metric["latency"][-1]["value"] if metric["latency"] else 0
        latest_success_rate = metric["success_rate"][-1]["value"] if metric["success_rate"] else 0
        key_metrics.append({
            "服务名称": metric["service_name"],
            "IP": metric["ip"],
            "最新响应时间(ms)": latest_latency,
            "最新成功率(%)": latest_success_rate,
            "状态": "异常" if latest_latency > 500 or latest_success_rate < 90 else "正常"
        })

        formatted_data = {
            "service_id": service_id,
            "关键指标": key_metrics,
            "日志统计": {
                "总日志数": len(related_data.get("logs", [])),
                "错误日志数": len([log for log in related_data.get("logs", []) if log["log_level"] == "ERROR"])
            },
            "告警统计": {
                "告警总数": len(related_data.get("alerts", [])),
                "严重告警数": len([a for a in related_data.get("alerts", []) if a["severity"] == "CRITICAL"])
            }
        }
    return json.dumps(formatted_data, ensure_ascii=False, indent=2)

def retrieve_related_data_by_host_id(host_id: str) -> str:
    """
    工具：通过host_id查询主机关联数据
    输出包含：主机资源指标、部署服务、日志、告警（证券主机核心观测维度）
    """
    if not host_id or not host_id.startswith("H"):
        return "错误：无效的host_id格式，需以'H'开头（如H001）"

    related_data = loader.get_data_by_host_id(host_id)
    if not related_data["resources"]:
        return f"未查询到host_id={host_id}的主机数据"

    # 提取主机资源最新指标
    resources = related_data["resources"]
    latest_resources = {
        "CPU使用率(%)": resources["cpu_usage"][-1]["value"] if resources["cpu_usage"] else 0,
        "内存使用率(%)": resources["memory_usage"][-1]["value"] if resources["memory_usage"] else 0,
        "磁盘使用率(%)": resources["disk_usage"][-1]["value"] if resources["disk_usage"] else 0,
        "网络时延(ms)": resources["network_latency"][-1]["value"] if resources["network_latency"] else 0,
        "网络丢包率(%)": resources["network_loss"][-1]["value"] if resources["network_loss"] else 0
    }

    formatted_data = {
        "host_id": host_id,
        "主机名称": related_data["resources"]["host_name"],
        "IP": related_data["resources"]["ip"],
        "交换机ID": related_data["resources"]["switch_id"],
        "最新资源指标": latest_resources,
        "部署服务": [service["service_name"] for service in related_data.get("services", [])],
        "日志数": len(related_data.get("logs", [])),
        "告警数": len(related_data.get("alerts", []))
    }
    return json.dumps(formatted_data, ensure_ascii=False, indent=2)

def retrieve_failure_plans_tool(query: str, business_domain: str = None, critical_level: str = None) -> str:
    """
    工具：检索故障预案（支持业务域、严重级别过滤，适配证券场景）
    参数：
        - query: 故障特征查询文本（如"Pod状态NotReady 连接池满"）
        - business_domain: 业务域过滤（如"交易核心"、"核心数据库"）
        - critical_level: 严重级别过滤（如"P0"、"P1"）
    返回：匹配的故障预案详情（含处理步骤、验证指标）
    """
    if not query:
        return "错误：查询文本不能为空"

    # 调用RAG检索相关预案
    retrieved_docs = rag.retrieve_plans(
        query=query,
        business_domain=business_domain,
        critical_level=critical_level,
        k=3  # 返回Top3最相关预案
    )

    if not retrieved_docs:
        return "未检索到匹配的故障预案，请补充更多故障特征"

    # 格式化检索结果（突出证券场景关键信息：合规要求、业务影响）
    result = []
    for idx, doc in enumerate(retrieved_docs, 1):
        # 从元数据和内容中提取关键信息
        metadata = doc.metadata
        content = doc.page_content

        # 解析故障特征（用于匹配验证）
        failure_features = []
        if "故障特征：" in content:
            features_part = content.split("故障特征：")[1].split("影响范围：")[0].strip()
            failure_features = [f.strip() for f in features_part.split(chr(10)) if f.strip()]

        result.append({
            "匹配排名": idx,
            "故障编码": metadata["failure_code"],
            "故障类型": metadata["failure_type"],
            "业务域": metadata["business_domain"],
            "严重级别": metadata["critical_level"],
            "核心故障特征": failure_features[:3],  # 显示前3个核心特征
            "参考文档": metadata["reference_doc"],
            "匹配度说明": "基于故障特征语义相似度排序，优先推荐最贴合当前场景的预案"
        })

    # 补充完整预案内容（供智能体进一步分析）
    result.append({
        "完整预案详情": "\n\n".join(
            [f"【预案{idx}】\n{doc.page_content}" for idx, doc in enumerate(retrieved_docs, 1)])
    })

    return json.dumps(result, ensure_ascii=False, indent=2)

def get_alert_aggregation_tool(start_time: str = None, end_time: str = None, severity: str = None) -> str:
    """
    工具：按时间窗口和严重级别聚合告警数据
    适配证券场景：优先聚合P0/P1级告警（核心业务故障）
    """

    # 校验时间格式（ISO格式：YYYY-MM-DDTHH:MM:SS）
    def is_valid_iso_time(time_str: str) -> bool:
        try:
            from datetime import datetime
            datetime.fromisoformat(time_str)
            return True
        except:
            return False

    if start_time and not is_valid_iso_time(start_time):
        return "错误：start_time格式无效，需为ISO格式（如2024-05-20T14:30:00）"
    if end_time and not is_valid_iso_time(end_time):
        return "错误：end_time格式无效，需为ISO格式（如2024-05-20T16:30:00）"

    # 聚合告警
    alerts = loader.observability_data.get("alerts", [])
    filtered_alerts = []

    for alert in alerts:
        # 时间过滤
        alert_time = alert["timestamp"]
        if start_time and alert_time:
            continue
        if end_time and alert_time > end_time:
            continue
        # 严重级别过滤
        if severity and alert["severity"] != severity:
            continue
        filtered_alerts.append(alert)

    # 按服务/主机分组统计（证券场景关注核心服务告警）
    alert_groups = {}
    for alert in filtered_alerts:
        key = alert.get("service_id") or alert.get("host_id") or alert.get("switch_id")
        if key not in alert_groups:
            alert_groups[key] = []
        alert_groups[key].append(alert)

    # 格式化输出
    formatted_result = {
        "统计信息": {
            "时间窗口": f"{start_time or '最早时间'} 至 {end_time or '最新时间'}",
            "严重级别": severity or "所有级别",
            "总告警数": len(filtered_alerts),
            "涉及对象数": len(alert_groups),
            "P0级告警数": len([a for a in filtered_alerts if a["severity"] == "CRITICAL"]),
            "核心业务告警数": len(
                [a for a in filtered_alerts if a.get("service_id") in ["S001", "S002", "S003", "S005"]])
        },
        "分组告警详情": {
            key: {
                "告警数": len(alerts),
                "告警内容": [{"alert_id": a["alert_id"], "content": a["content"], "time": a["timestamp"]} for a in
                             alerts]
            } for key, alerts in alert_groups.items()
        }
    }

    return json.dumps(formatted_result, ensure_ascii=False, indent=2)

# ===================== 工具注册（LangChain格式） =====================
tools = [
    Tool(
        name="retrieve_by_trace_id",
        func=retrieve_related_data_by_trace_id,
        description="通过trace_id查询全链路关联数据（日志、调用链、告警），适用于已知trace_id的故障排查"
    ),
    Tool(
        name="retrieve_by_service_id",
        func=retrieve_related_data_by_service_id,
        description="通过service_id查询服务关联数据（指标、日志、告警），适用于定位具体服务故障"
    ),
    Tool(
        name="retrieve_by_host_id",
        func=retrieve_related_data_by_host_id,
        description="通过host_id查询主机关联数据（资源、服务、日志、告警），适用于硬件/主机层面故障排查"
    ),
    Tool(
        name="retrieve_failure_plans",
        func=retrieve_failure_plans_tool,
        description="根据故障特征检索匹配的故障预案，支持按业务域（如交易核心）、严重级别（如P0）过滤，核心工具"
    ),
    Tool(
        name="aggregate_alerts",
        func=get_alert_aggregation_tool,
        description="按时间窗口和严重级别聚合告警数据，优先展示核心业务（交易、行情、风控、数据库）告警"
    )
]

# 工具节点（支持智能体自动调用工具）
tool_node = ToolNode(tools)

# ===================== 智能体状态定义（全局共享状态） =====================
class AnalysisState(TypedDict):
    """故障分析系统全局状态（贯穿所有智能体）"""
    # 输入信息
    user_query: str  # 用户原始查询（如"交易核心服务响应慢"）
    time_window: Dict[str, str] = None  # 时间窗口（start_time, end_time）
    target_service_id: str = None  # 目标服务ID（如S001）
    target_trace_id: str = None  # 目标trace_id（如TRACE-XXXX）
    target_host_id: str = None  # 目标host_id（如H001）

    # 中间结果
    alert_aggregation: str = None  # 告警聚合结果
    related_data: Dict[str, str] = None  # 关联数据（按trace_id/service_id/host_id分类）
    failure_features_extracted: List[str] = None  # 提取的故障特征
    matched_failure_code: str = None  # 匹配的故障编码（如F005）
    matched_plans: str = None  # 匹配的故障预案

    # 最终结果
    root_cause_analysis: str = None  # 根因分析报告
    recommended_plan: str = None  # 推荐的应急预案
    validation_suggestion: str = None  # 验证建议（金融场景合规要求）

# ===================== 智能体定义（分工明确+金融场景适配） =====================
def data_loading_agent(state: AnalysisState) -> AnalysisState:
    """
    数据加载智能体：加载并预处理所有可观测数据，构建关联索引
    核心职责：初始化数据、校验数据完整性、预处理关键信息
    """
    print("🔧 数据加载智能体执行中...")

    # 校验核心数据完整性（证券场景数据不可缺失）
    required_data_types = ["alerts", "service_logs", "trace_data", "interface_metrics"]
    missing_data = [dt for dt in required_data_types if len(loader.observability_data.get(dt, [])) == 0]
    if missing_data:
        raise ValueError(f"核心可观测数据缺失：{','.join(missing_data)}，无法进行故障分析")

    # 预处理告警聚合（默认聚合最近2小时数据）
    from datetime import datetime, timedelta
    current_time = datetime.now().isoformat()
    two_hours_ago = (datetime.now() - timedelta(hours=2)).isoformat()
    alert_aggregation = get_alert_aggregation_tool(
        start_time=two_hours_ago,
        end_time=current_time,
        severity="CRITICAL"  # 优先聚合严重告警
    )

    return {
        **state,
        "alert_aggregation": alert_aggregation,
        "time_window": {"start_time": two_hours_ago, "end_time": current_time},
        "related_data": {"alert_aggregation": alert_aggregation}
    }

def alert_aggregation_agent(state: AnalysisState) -> AnalysisState:
    """
    告警聚合智能体：按时间窗口、业务域聚合告警，提取核心告警信息
    核心职责：聚焦关键告警、过滤噪音、定位受影响范围
    """
    print("🔧 告警聚合智能体执行中...")

    user_query = state["user_query"]
    time_window = state["time_window"]
    alert_aggregation = state["alert_aggregation"]

    # 解析用户查询中的时间窗口（如"今天14点到16点"）
    # 简化实现：此处可扩展自然语言时间解析（如使用langchain的TimeParser）
    start_time = time_window["start_time"]
    end_time = time_window["end_time"]

    # 二次聚合（根据用户查询过滤）
    if "交易" in user_query:
        # 聚合交易核心服务（S001）相关告警
        aggregated = get_alert_aggregation_tool(
            start_time=start_time,
            end_time=end_time,
            severity="CRITICAL"
        )
    elif "数据库" in user_query:
        # 聚合数据库服务（S005）相关告警
        aggregated = get_alert_aggregation_tool(
            start_time=start_time,
            end_time=end_time,
            severity="CRITICAL"
        )
    elif "主机" in user_query or "服务器" in user_query:
        # 聚合主机相关告警
        aggregated = get_alert_aggregation_tool(
            start_time=start_time,
            end_time=end_time,
            severity="CRITICAL"
        )
    else:
        # 默认聚合所有严重告警
        aggregated = alert_aggregation

    # 提取受影响的核心对象（服务/主机/交换机）
    aggregated_json = json.loads(aggregated)
    affected_objects = list(aggregated_json["分组告警详情"].keys())
    print(
        f"⚠️  告警聚合结果：受影响核心对象 {len(affected_objects)} 个，严重告警 {aggregated_json['统计信息']['P0级告警数']} 个")

    return {
        **state,
        "alert_aggregation": aggregated,
        "related_data": {**state["related_data"], "alert_aggregation": aggregated},
        "affected_objects": affected_objects
    }

def failure_location_agent(state: AnalysisState) -> AnalysisState:
    """
    故障定位智能体：基于聚合告警和关联数据，定位故障根源对象（硬件/软件/业务）
    核心职责：分层定位（主机→服务→接口）、缩小故障范围
    """
    print("🔧 故障定位智能体执行中...")

    alert_aggregation = json.loads(state["alert_aggregation"])
    affected_objects = state.get("affected_objects", [])
    user_query = state["user_query"]

    # 分层定位逻辑（证券场景：硬件→软件→业务）
    failure_layer = "unknown"
    target_object = None

    # 1. 硬件层定位（主机/交换机故障）
    hardware_objects = [obj for obj in affected_objects if obj.startswith("H") or obj.startswith("SW")]
    if hardware_objects and ("主机" in user_query or "交换机" in user_query or "网络" in user_query):
        failure_layer = "hardware"
        target_object = hardware_objects[0]  # 取第一个受影响硬件
        # 查询硬件关联数据
        if target_object.startswith("H"):
            related_data = retrieve_related_data_by_host_id(target_object)
            state["target_host_id"] = target_object
        else:  # SW开头（交换机）
            # 交换机数据通过元数据查询（简化实现）
            switch = next((s for s in metadata["switches"] if s["switch_id"] == target_object), None)
            related_data = json.dumps({
                "switch_info": switch,
                "affected_hosts": [h["host_id"] for h in metadata["hosts"] if h["switch_id"] == target_object]
            }, ensure_ascii=False, indent=2)

    # 2. 软件层定位（服务故障）
    elif not failure_layer:
        service_objects = [obj for obj in affected_objects if obj.startswith("S")]
        if service_objects:
            failure_layer = "software"
            target_object = service_objects[0]  # 取第一个受影响服务
            # 查询服务关联数据
            related_data = retrieve_related_data_by_service_id(target_object)
            print(target_object, related_data)
            state["target_service_id"] = target_object

    # 3. 业务层定位（接口/URL故障）
    elif not failure_layer and "接口" in user_query or "URL" in user_query:
        failure_layer = "business"
        # 从告警中提取接口信息
        for obj, alerts in alert_aggregation["分组告警详情"].items():
            for alert in alerts["告警内容"]:
                if "接口" in alert["content"] or "URL" in alert["content"]:
                    target_object = obj
                    break
            if target_object:
                break

    # 输出定位结果
    location_result = {
        "故障分层": failure_layer,
        "定位对象": target_object,
        "定位依据": f"基于{len(affected_objects)}个受影响对象聚合分析，优先定位核心故障点",
        "关联数据摘要": json.loads(related_data) if related_data else {}
    }

    print(f"📍 故障定位结果：{failure_layer}层故障，定位对象：{target_object}")

    return {
        **state,
        "failure_layer": failure_layer,
        "target_object": target_object,
        "related_data": {**state["related_data"], "location_related": related_data}
    }

def root_cause_agent(state: AnalysisState) -> AnalysisState:
    """
    根因分析智能体：基于故障特征、关联数据，匹配故障类型并生成根因报告
    核心职责：提取故障特征、匹配RAG知识库、生成标准化根因分析（金融场景合规要求）
    """
    print("🔧 根因分析智能体执行中...")

    # 提取关键信息
    related_data = state["related_data"]
    target_object = state["target_object"]
    failure_layer = state["failure_layer"]
    user_query = state["user_query"]

    # 提取故障特征（从告警、日志、指标中）
    failure_features = []

    # 1. 从告警中提取特征
    alert_aggregation = json.loads(related_data["alert_aggregation"])
    for obj, alerts in alert_aggregation["分组告警详情"].items():
        for alert in alerts["告警内容"]:
            failure_features.append(alert["content"])

    # 2. 从服务关联数据中提取特征（如响应时间、成功率）
    if state.get("target_service_id"):
        service_data = json.loads(related_data.get("location_related", "{}"))
        for metric in service_data.get("关键指标", []):
            if metric["最新响应时间(ms)"] > 500:
                failure_features.append(f"响应时间超标（{metric['最新响应时间(ms)']}ms）")
            if metric["最新成功率(%)"] < 90:
                failure_features.append(f"成功率过低（{metric['最新成功率(%)']}%）")

    # 3. 从主机关联数据中提取特征（如CPU、内存使用率）
    if state.get("target_host_id"):
        host_data = json.loads(related_data.get("location_related", "{}"))
        resources = host_data.get("最新资源指标", {})
        if resources.get("CPU使用率(%)") > 85:
            failure_features.append(f"CPU使用率超标（{resources['CPU使用率(%)']}%）")
        if resources.get("内存使用率(%)") > 90:
            failure_features.append(f"内存使用率超标（{resources['内存使用率(%)']}%）")
        if resources.get("网络时延(ms)") > 200:
            failure_features.append(f"网络时延超标（{resources['网络时延(ms)']}ms）")

    # 去重并简化故障特征
    failure_features = list(set([f[:50] for f in failure_features if f]))  # 去重+截断
    print(f"🔍 提取故障特征：{failure_features}")

    # 调用RAG检索匹配的故障类型
    query_text = "；".join(failure_features)
    # 按故障分层和业务域过滤
    business_domain = ""
    if state.get("target_service_id"):
        service = next((s for s in metadata["services"] if s["service_id"] == state["target_service_id"]), None)
        business_domain = service["business_domain"] if service else ""

    retrieved_plans = retrieve_failure_plans_tool(
        query=query_text,
        business_domain=business_domain,
        critical_level="P0"  # 优先匹配紧急故障
    )
    retrieved_plans_json = json.loads(retrieved_plans)

    # 匹配故障编码（取Top1匹配结果）
    matched_failure_code = None
    matched_failure_type = None
    if retrieved_plans_json and "匹配排名" in retrieved_plans_json[0]:
        matched_failure_code = retrieved_plans_json[0]["故障编码"]
        matched_failure_type = retrieved_plans_json[0]["故障类型"]

    # 生成标准化根因分析报告（金融场景需包含：故障类型、影响范围、合规风险）
    root_cause_report = f"""
# 证券金融场景故障根因分析报告
## 1. 故障基本信息
- 故障定位对象：{target_object}
- 故障分层：{failure_layer}（硬件层/软件层/业务层）
- 匹配故障类型：{matched_failure_type or '未明确匹配'}
- 故障编码：{matched_failure_code or '无'}
- 分析时间窗口：{state['time_window']['start_time']} 至 {state['time_window']['end_time']}

## 2. 核心故障特征
{chr(10).join([f"- {f}" for f in failure_features])}

## 3. 影响范围分析（证券业务视角）
- 直接影响服务/设备：{target_object}
- 间接影响业务：{business_domain or '核心交易相关业务'}
- 合规风险等级：{'高' if matched_failure_code in ['F001', 'F003', 'F004', 'F005'] else '中'}
- 潜在业务损失：{'可能导致交易中断、客户投诉、合规处罚' if matched_failure_code in ['F001', 'F003', 'F005'] else '可能导致业务延迟、体验下降'}

## 4. 根因判定依据
1. 告警聚合：共检测到 {alert_aggregation['统计信息']['总告警数']} 条告警，其中 {alert_aggregation['统计信息']['P0级告警数']} 条紧急告警
2. 关联数据验证：{target_object} 相关指标/日志/资源数据异常（如响应时间、CPU使用率、错误日志）
3. RAG知识库匹配：故障特征与 {matched_failure_type or '无'} 相似度最高（匹配度Top1）

## 5. 建议下一步操作
1. 验证故障根因：通过 {state['target_service_id'] or state['target_host_id']} 关联的trace_id进一步确认
2. 执行应急预案：参考匹配的故障预案进行紧急处置
3. 合规记录：按证券行业要求，记录故障处理过程及结果
"""

    return {
        **state,
        "failure_features_extracted": failure_features,
        "matched_failure_code": matched_failure_code,
        "matched_failure_type": matched_failure_type,
        "root_cause_analysis": root_cause_report,
        "related_data": {**state["related_data"], "retrieved_plans": retrieved_plans}
    }

def plan_recommendation_agent(state: AnalysisState) -> AnalysisState:
    """
    预案推荐智能体：基于根因分析结果，从RAG知识库推荐适配的应急预案
    核心职责：金融场景适配、合规校验、验证指标明确
    """
    print("🔧 预案推荐智能体执行中...")

    # 提取关键信息
    matched_failure_code = state["matched_failure_code"]
    matched_failure_type = state["matched_failure_type"]
    root_cause_analysis = state["root_cause_analysis"]
    retrieved_plans = json.loads(state["related_data"]["retrieved_plans"])
    target_object = state["target_object"]

    # 优先使用匹配的故障编码获取完整预案
    recommended_plan = None
    if matched_failure_code:
        # 从RAG知识库中获取完整预案（或直接从failure_plans中获取）
        full_plan = loader.get_failure_plan_by_code(matched_failure_code)
        if full_plan:
            # 适配当前故障场景（替换占位符、补充当前对象信息）
            emergency_plan = [step.replace("{service_name}", target_object)
                              .replace("{host_name}", target_object)
                              .replace("{switch_name}", target_object)
                              for step in full_plan["emergency_plan"]]

            # 构建推荐预案
            recommended_plan = f"""
# 证券金融场景应急预案推荐（{matched_failure_type}）
## 1. 预案基本信息
- 故障编码：{full_plan['failure_code']}
- 业务域：{full_plan['business_domain']}
- 严重级别：{full_plan['critical_level']}
- 参考文档：{full_plan['reference_doc']}
- 适配当前故障对象：{target_object}

## 2. 紧急处置步骤（按优先级排序）
{chr(10).join([f"{idx + 1}. {step}" for idx, step in enumerate(emergency_plan)])}

## 3. 合规要求说明（证券行业特有）
1. 处置权限：需由 {full_plan.get('compliance_requirement', '运维经理+合规专员')} 共同授权执行
2. 操作记录：所有步骤需记录操作人、操作时间、操作结果，存档至《生产故障处置台账》
3. 上报流程：若处置时间超过 {full_plan.get('report_threshold', '30分钟')}，需立即上报至监管对接人

## 4. 验证指标与成功标准
- 核心验证指标：{chr(10).join([f"- {metric}" for metric in full_plan['validation_metrics']])}
- 成功标准：所有验证指标达标并持续稳定 {full_plan.get('stable_duration', '15分钟')} 以上
- 回滚条件：若执行后指标未改善，立即执行回滚操作（步骤：{full_plan.get('rollback_step', '参考参考文档第5节')}）

## 5. 注意事项（金融场景重点）
- 数据一致性：处置过程中需确保交易数据、客户资金数据一致性，避免出现对账差异
- 流量控制：核心业务处置时需提前做好流量切分，避免影响正常交易
- 舆情管控：若故障影响客户，需配合客服团队发布统一公告，避免负面舆情
        """

    # 若未匹配到完整预案，使用RAG检索结果生成通用建议
    if not recommended_plan and retrieved_plans:
        recommended_plan = f"""
# 证券金融场景通用处置建议
## 1. 基于检索结果的适配建议
{chr(10).join([f"### 预案{idx + 1}（匹配度Top{idx + 1}）\n{plan['完整预案详情'].split('【预案')[idx + 1].split('】')[1]}"
           for idx, plan in enumerate(retrieved_plans[:2])])}

## 2. 通用合规要求
1. 所有操作需符合《证券期货业信息系统应急预案编制指南》（JR/T 0068-2020）
2. 处置完成后需提交《应急处置总结报告》至合规部备案
3. 涉及客户数据的操作需严格遵循《个人信息保护法》相关要求

## 3. 验证建议
- 实时监控核心指标：响应时间、成功率、资源使用率
- 业务验证：执行测试交易/查询，确保功能正常
- 数据验证：核对前后台数据一致性，避免数据丢失或错误
        """

    # 生成验证建议（金融场景需明确可量化指标）
    validation_suggestion = f"""
# 故障处置验证建议（证券场景专用）
## 1. 实时监控指标（需持续观测15分钟）
- 服务层：响应时间0ms，成功率>99.9%，错误率
- 资源层：CPU使用率，内存使用率%，网络时延0ms，丢包率<0.1%
- 业务层：交易下单/撤单成功率100%，行情更新延迟数据无差异

## 2. 人工验证步骤
1. 功能验证：执行核心业务流程（如股票买入/卖出、基金申购/赎回）
2. 数据验证：对比故障前后数据（如客户资产、交易记录、风控规则）
3. 合规验证：检查操作日志完整性、授权流程合规性

## 3. 验收标准
- 所有监控指标达标且稳定15分钟以上
- 人工验证无异常，业务功能正常
- 无新增告警，历史告警全部清除
- 操作记录完整存档，符合监管要求
"""

    return {
        **state,
        "recommended_plan": recommended_plan,
        "validation_suggestion": validation_suggestion
    }

# ===================== 工作流定义（LangGraph） =====================
def should_call_tools(state: AnalysisState) -> str:
    """判断是否需要调用工具（基于当前状态）"""
    # 若已获取关联数据且匹配到故障预案，直接进入预案推荐
    if state.get("related_data") and state.get("matched_failure_code"):
        return "plan_recommendation"
    # 否则继续调用工具补充数据
    return "tools"

def finalize_agent(state: AnalysisState) -> AnalysisState:
    """最终整合智能体：汇总所有结果，生成最终报告"""
    print("🔧 最终整合智能体执行中...")

    final_report = f"""
# 证券金融级故障分析与预案推荐最终报告
==========================================
报告生成时间：{datetime.now().isoformat()}
分析场景：{state['user_query']}
故障定位对象：{state['target_object']}
匹配故障类型：{state['matched_failure_type'] or '未明确'}
故障编码：{state['matched_failure_code'] or '无'}
==========================================

## 一、故障根因分析
{state['root_cause_analysis']}

## 二、应急预案推荐
{state['recommended_plan']}

## 三、处置验证建议
{state['validation_suggestion']}

## 四、合规提示（证券行业强制要求）
1. 本报告需存档至《生产故障处置台账》，保存期限不少于3年
2. 若故障影响客户权益，需在24小时内上报监管机构
3. 处置完成后7个工作日内完成故障复盘，优化应急预案
4. 所有操作需严格遵循《证券期货业信息安全管理办法》

## 五、附件
- 关联告警数据：{len(json.loads(state['alert_aggregation'])['分组告警详情'])} 个受影响对象，{json.loads(state['alert_aggregation'])['统计信息']['总告警数']} 条告警
- 关联日志/指标：详见相关数据附件（trace_id/service_id/host_id关联数据）
- 参考文档：{state.get('matched_failure_code') and loader.get_failure_plan_by_code(state['matched_failure_code'])['reference_doc'] or '无'}
"""

    # 保存最终报告（金融场景需持久化存档）
    report_dir = "failure_analysis_reports"
    os.makedirs(report_dir, exist_ok=True)
    report_filename = f"report_{datetime.now().strftime('%Y%m%d%H%M%S')}.md"
    report_path = os.path.join(report_dir, report_filename)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(final_report)

    print(f"✅ 最终报告生成完成！保存路径：{report_path}")

    return {**state, "final_report": final_report, "report_path": report_path}

# 构建LangGraph工作流
workflow = StateGraph(AnalysisState)

# 添加节点
workflow.add_node("data_loading", data_loading_agent)
workflow.add_node("alert_aggregation", alert_aggregation_agent)
workflow.add_node("failure_location", failure_location_agent)
workflow.add_node("root_cause_analysis", root_cause_agent)
workflow.add_node("tools", tool_node)
workflow.add_node("plan_recommendation", plan_recommendation_agent)
workflow.add_node("finalize", finalize_agent)

# 定义边（状态流转逻辑）
workflow.set_entry_point("data_loading")
workflow.add_edge("data_loading", "alert_aggregation")
workflow.add_edge("alert_aggregation", "failure_location")
workflow.add_edge("failure_location", "root_cause_analysis")
workflow.add_conditional_edges(
    "root_cause_analysis",
    should_call_tools,
    {
        "tools": "tools",
        "plan_recommendation": "plan_recommendation"
    }
)
workflow.add_edge("tools", "plan_recommendation")
workflow.add_edge("plan_recommendation", "finalize")
workflow.add_edge("finalize", END)

# 编译工作流
app = workflow.compile()

# ===================== 系统运行示例 =====================
def run_failure_analysis(user_query: str) -> AnalysisState:
    """运行故障分析系统（对外提供统一接口）"""
    print(f"🚀 启动证券金融级故障分析系统，查询：{user_query}")
    # 输入状态
    initial_state = {
        "user_query": user_query
    }
    # 运行工作流
    result = app.invoke(initial_state)
    # 输出最终报告
    print("\n" + "=" * 80)
    print("📋 最终故障分析报告")
    print("=" * 80)
    print(result["final_report"])
    return result

# 测试运行（模拟K8s Pod故障查询）
if __name__ == "__main__":
    # 示例1：查询交易核心服务Pod异常
    # result = run_failure_analysis("交易核心服务（S001）的Pod状态异常，大量请求失败")

    # 示例2：查询数据库索引删除故障（F001）
    result = run_failure_analysis("核心数据库（S005）查询变慢，出现大量慢查询日志")

    # 示例3：查询交换机切换故障（F003）
    # result = run_failure_analysis("核心业务区网络时延高，跨网段通信异常")