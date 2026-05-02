"""
AIOps Multi-Agent System with LangChain 1.0 + LangGraph
完整版：覆盖6种故障场景的智能运维系统
"""
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
import os
from typing import List, Dict, Annotated, TypedDict, Literal
import operator
from datetime import datetime, timedelta
import random

# LangChain Core
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# LangGraph
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode


# ==========================================
# Part 1: IT 层次模型 (7-Layer IT Hierarchy Model)
# ==========================================

class ITHierarchyModel:
    """
    7层IT架构模型 (自下而上):
    Layer 1: 物理基础设施 (Physical Infrastructure) - 交换机、宿主机
    Layer 2: 虚拟化层 (Virtualization) - 虚拟机、K8s节点
    Layer 3: 容器编排 (Orchestration) - K8s Pod、Deployment
    Layer 4: 中间件 (Middleware) - 数据库、消息队列、缓存
    Layer 5: 应用服务 (Application Services) - 微服务
    Layer 6: API网关 (API Gateway) - 对外接口
    Layer 7: 业务视图 (Business) - 关键业务流程/URL
    """

    def __init__(self):
        # Layer 1: 物理基础设施
        self.switches = {
            "sw-core-01": {"location": "IDC-A", "status": "Active", "redundancy": "sw-core-02"},
            "sw-core-02": {"location": "IDC-A", "status": "Standby"},
            "sw-data-01": {"location": "IDC-B", "status": "Active"}
        }

        self.physical_hosts = {
            "host-esx-01": {"type": "hypervisor", "cpu": 64, "memory": 512, "switch": "sw-core-01",
                            "vms": ["vm-k8s-node-01", "vm-k8s-node-02"]},
            "host-esx-02": {"type": "hypervisor", "cpu": 64, "memory": 512, "switch": "sw-core-01",
                            "vms": ["vm-k8s-node-03"]},
            "host-db-bare-01": {"type": "bare-metal", "cpu": 128, "memory": 1024, "switch": "sw-data-01",
                                "services": ["mysql-primary"]},
        }

        # Layer 2: 虚拟化 & K8s 节点
        self.virtual_machines = {
            "vm-k8s-node-01": {"host": "host-esx-01", "ip": "192.168.1.101", "role": "k8s-worker"},
            "vm-k8s-node-02": {"host": "host-esx-01", "ip": "192.168.1.102", "role": "k8s-worker"},
            "vm-k8s-node-03": {"host": "host-esx-02", "ip": "192.168.1.103", "role": "k8s-worker"},
        }

        # Layer 3: K8s 资源
        self.k8s_pods = {
            "order-svc-pod-1": {"deployment": "order-service", "node": "vm-k8s-node-01", "ip": "10.244.1.5",
                                "status": "Running"},
            "order-svc-pod-2": {"deployment": "order-service", "node": "vm-k8s-node-02", "ip": "10.244.1.6",
                                "status": "Running"},
            "payment-svc-pod-1": {"deployment": "payment-service", "node": "vm-k8s-node-02", "ip": "10.244.2.3",
                                  "status": "Running"},
            "scheduler-job-pod-1": {"job": "daily-report-job", "node": "vm-k8s-node-03", "ip": "10.244.3.2",
                                    "status": "Running"},
        }

        # Layer 4: 中间件
        self.databases = {
            "mysql-primary": {
                "host": "host-db-bare-01",
                "ip": "192.168.2.10",
                "type": "MySQL",
                "version": "8.0.32",
                "max_connections": 1000,
                "databases": ["order_db", "user_db"]
            }
        }

        # Layer 5: 应用服务
        self.services = {
            "order-service": {
                "type": "deployment",
                "pods": ["order-svc-pod-1", "order-svc-pod-2"],
                "dependencies": ["mysql-primary", "payment-service"],
                "endpoints": ["/api/order/create", "/api/order/query"]
            },
            "payment-service": {
                "type": "deployment",
                "pods": ["payment-svc-pod-1"],
                "dependencies": ["mysql-primary"],
                "endpoints": ["/api/payment/process"]
            },
            "daily-report-job": {
                "type": "cronjob",
                "schedule": "0 2 * * *",
                "pods": ["scheduler-job-pod-1"],
                "dependencies": ["mysql-primary"]
            }
        }

        # Layer 6-7: 业务视图
        self.business_flows = {
            "下单流程": {
                "critical_path": ["order-service", "payment-service", "mysql-primary"],
                "key_urls": ["/api/order/create"]
            }
        }

    def get_impact_scope(self, failed_component: str, component_type: str):
        """根据故障组件，向上分析影响范围 (Bottom-Up Impact Analysis)"""
        impacts = []

        if component_type == "switch":
            # 交换机故障影响所有连接的主机
            for host, info in self.physical_hosts.items():
                if info.get("switch") == failed_component:
                    impacts.append(f"Host: {host}")
                    if "vms" in info:
                        impacts.extend([f"VM: {vm}" for vm in info["vms"]])

        elif component_type == "host":
            # 宿主机故障影响上面的VM和Pod
            if failed_component in self.physical_hosts:
                vms = self.physical_hosts[failed_component].get("vms", [])
                impacts.extend([f"VM: {vm}" for vm in vms])

                for pod, pod_info in self.k8s_pods.items():
                    if pod_info.get("node") in vms:
                        impacts.append(f"Pod: {pod}")

        elif component_type == "database":
            # 数据库故障影响依赖它的所有服务
            for svc, svc_info in self.services.items():
                if failed_component in svc_info.get("dependencies", []):
                    impacts.append(f"Service: {svc}")

        return impacts

    def get_dependency_chain(self, service_name: str):
        """获取服务的下游依赖链 (Top-Down Analysis Path)"""
        if service_name not in self.services:
            return []

        dependencies = []
        svc_info = self.services[service_name]

        # Pod层
        for pod in svc_info.get("pods", []):
            dependencies.append({"layer": "Pod", "name": pod, "details": self.k8s_pods.get(pod, {})})

            # Node层
            pod_info = self.k8s_pods.get(pod, {})
            node = pod_info.get("node")
            if node:
                dependencies.append({"layer": "K8s Node", "name": node, "details": self.virtual_machines.get(node, {})})

                # Host层
                vm_info = self.virtual_machines.get(node, {})
                host = vm_info.get("host")
                if host:
                    dependencies.append(
                        {"layer": "Physical Host", "name": host, "details": self.physical_hosts.get(host, {})})

        # 下游服务依赖
        for dep in svc_info.get("dependencies", []):
            if dep in self.databases:
                dependencies.append({"layer": "Database", "name": dep, "details": self.databases[dep]})
            elif dep in self.services:
                dependencies.append({"layer": "Service", "name": dep, "details": self.services[dep]})

        return dependencies


# 实例化IT模型
it_model = ITHierarchyModel()


# ==========================================
# Part 2: 可观测数据模拟 (全场景覆盖)
# ==========================================

class ObservabilityDataStore:
    def __init__(self):
        self.current_time = datetime.now()

        # 初始化所有场景为正常状态
        self.active_scenario = None
        self.reset_to_normal()

    def reset_to_normal(self):
        """正常状态的基线数据"""
        self.metrics = {
            "order-service": {
                "golden_signals": {
                    "qps": 450,
                    "latency_p99_ms": 120,
                    "latency_p50_ms": 45,
                    "error_rate_pct": 0.1,
                    "success_rate_pct": 99.9
                },
                "resource": {"cpu_pct": 35, "memory_pct": 60}
            },
            "payment-service": {
                "golden_signals": {
                    "qps": 200,
                    "latency_p99_ms": 80,
                    "error_rate_pct": 0.05,
                    "success_rate_pct": 99.95
                }
            },
            "mysql-primary": {
                "resource": {
                    "cpu_pct": 40,
                    "memory_pct": 70,
                    "active_connections": 350,
                    "max_connections": 1000,
                    "slow_queries_per_sec": 0.5
                }
            }
        }

        self.logs = {}
        self.traces = []
        self.alerts = []
        self.k8s_events = {}

    def inject_scenario(self, scenario_id: int):
        """注入6种故障场景之一"""
        self.active_scenario = scenario_id

        if scenario_id == 1:
            self._inject_scenario_1_index_deleted()
        elif scenario_id == 2:
            self._inject_scenario_2_scheduler_down()
        elif scenario_id == 3:
            self._inject_scenario_3_switch_failover()
        elif scenario_id == 4:
            self._inject_scenario_4_host_failure()
        elif scenario_id == 5:
            self._inject_scenario_5_pod_not_ready()
        elif scenario_id == 6:
            self._inject_scenario_6_sql_exception()

    # --- 场景1: 删除数据库索引 ---
    def _inject_scenario_1_index_deleted(self):
        """故障: 某DBA误删除了order_db.orders表的idx_create_time索引"""
        self.metrics["mysql-primary"]["resource"]["cpu_pct"] = 95
        self.metrics["mysql-primary"]["resource"]["slow_queries_per_sec"] = 45
        self.metrics["order-service"]["golden_signals"]["latency_p99_ms"] = 8500
        self.metrics["order-service"]["golden_signals"]["error_rate_pct"] = 5.2

        self.logs["mysql-primary"] = [
            f"[{self.current_time}] [WARN] Query execution time: 12.5s - SELECT * FROM orders WHERE create_time > '2026-01-01' ORDER BY create_time DESC LIMIT 100",
            f"[{self.current_time}] [SLOW] Rows examined: 5000000, Rows sent: 100",
            f"[{self.current_time}] [INFO] Index idx_create_time on table orders was dropped by user 'dba_admin'"
        ]

        self.logs["order-service"] = [
            f"[{self.current_time}] [ERROR] Query timeout: com.mysql.cj.jdbc.exceptions.CommunicationsException: Communications link failure",
            f"[{self.current_time}] [WARN] Request /api/order/query?date=2026-01-01 took 9200ms"
        ]

        self.alerts.append({
            "time": self.current_time,
            "severity": "Critical",
            "source": "mysql-primary",
            "message": "MySQL CPU使用率达到95%, 超过阈值80%"
        })

        self.alerts.append({
            "time": self.current_time,
            "severity": "Warning",
            "source": "order-service",
            "message": "API /api/order/query P99延迟8.5s, 超过SLA 500ms"
        })

    # --- 场景2: 关闭调度实例 ---
    def _inject_scenario_2_scheduler_down(self):
        """故障: 定时任务实例被误停止, 导致日报生成失败"""
        self.k8s_events["scheduler-job-pod-1"] = {
            "status": "Terminated",
            "reason": "Stopped by user kubectl delete",
            "exit_code": 137,
            "last_transition": self.current_time - timedelta(minutes=30)
        }

        self.logs["daily-report-job"] = [
            f"[{self.current_time - timedelta(minutes=35)}] [INFO] Starting daily report generation...",
            f"[{self.current_time - timedelta(minutes=30)}] [ERROR] Received SIGTERM signal, shutting down gracefully",
            f"[{self.current_time - timedelta(minutes=30)}] [ERROR] Job terminated before completion"
        ]

        self.alerts.append({
            "time": self.current_time - timedelta(minutes=25),
            "severity": "Warning",
            "source": "daily-report-job",
            "message": "CronJob daily-report-job 执行失败, 上次成功时间: 24小时前"
        })

    # --- 场景3: 交换机切换 ---
    def _inject_scenario_3_switch_failover(self):
        """故障: 核心交换机sw-core-01故障, 触发主备切换"""
        self.logs["sw-core-01"] = [
            f"[{self.current_time - timedelta(minutes=5)}] [CRITICAL] Port gi0/1 link down",
            f"[{self.current_time - timedelta(minutes=5)}] [CRITICAL] VRRP state change: MASTER -> FAULT",
            f"[{self.current_time - timedelta(minutes=5)}] [INFO] Failover to sw-core-02 initiated"
        ]

        # 交换机切换导致短暂网络抖动
        self.metrics["order-service"]["golden_signals"]["error_rate_pct"] = 12.5
        self.metrics["order-service"]["golden_signals"]["qps"] = 180  # 流量下降

        self.logs["order-service"] = [
            f"[{self.current_time - timedelta(minutes=4)}] [ERROR] Connection reset by peer: java.net.SocketException",
            f"[{self.current_time - timedelta(minutes=4)}] [ERROR] Unable to reach mysql-primary at 192.168.2.10:3306"
        ]

        self.traces.append({
            "trace_id": "abc123",
            "start_time": self.current_time - timedelta(minutes=4),
            "duration_ms": 5000,
            "spans": [
                {"service": "order-service", "operation": "POST /api/order/create", "duration_ms": 50, "status": "ok"},
                {"service": "payment-service", "operation": "charge", "duration_ms": 4800, "status": "error",
                 "error": "Connection timeout"}
            ]
        })

        self.alerts.append({
            "time": self.current_time - timedelta(minutes=5),
            "severity": "Critical",
            "source": "sw-core-01",
            "message": "Network switch failover event detected"
        })

    # --- 场景4: 宿主机故障 ---
    def _inject_scenario_4_host_failure(self):
        """故障: host-esx-01物理机电源故障"""
        self.k8s_events["order-svc-pod-1"] = {
            "status": "NodeNotReady",
            "reason": "Node vm-k8s-node-01 lost heartbeat",
            "last_transition": self.current_time - timedelta(minutes=2)
        }

        self.k8s_events["order-svc-pod-2"] = {
            "status": "NodeNotReady",
            "reason": "Node vm-k8s-node-02 lost heartbeat",
            "last_transition": self.current_time - timedelta(minutes=2)
        }

        self.metrics["order-service"]["golden_signals"]["qps"] = 0
        self.metrics["order-service"]["golden_signals"]["error_rate_pct"] = 100

        self.logs["host-esx-01"] = [
            f"[{self.current_time - timedelta(minutes=3)}] [CRITICAL] Power supply A failed",
            f"[{self.current_time - timedelta(minutes=3)}] [CRITICAL] Power supply B failed",
            f"[{self.current_time - timedelta(minutes=2)}] [CRITICAL] System shutdown initiated due to power loss"
        ]

        self.alerts.append({
            "time": self.current_time - timedelta(minutes=2),
            "severity": "Critical",
            "source": "host-esx-01",
            "message": "物理主机失联, 上面运行的2个VM全部离线"
        })

    # --- 场景5: Pod NotReady (数据库连接池满) ---
    def _inject_scenario_5_pod_not_ready(self):
        """故障: 大查询导致DB连接池耗尽, Pod健康检查失败"""
        self.metrics["mysql-primary"]["resource"]["active_connections"] = 1000
        self.metrics["order-service"]["golden_signals"]["error_rate_pct"] = 18
        self.metrics["order-service"]["golden_signals"]["latency_p99_ms"] = 30000

        self.k8s_events["order-svc-pod-1"] = {
            "status": "NotReady",
            "reason": "ReadinessProbeFailed",
            "message": "HTTP probe failed with status: 503 Service Unavailable",
            "restart_count": 3
        }

        self.logs["order-service"] = [
            f"[{self.current_time}] [ERROR] HikariPool-1 - Connection is not available, request timed out after 30000ms",
            f"[{self.current_time}] [ERROR] org.springframework.dao.DataAccessResourceFailureException: Unable to acquire JDBC Connection",
            f"[{self.current_time}] [WARN] Health check failed: Database connection pool exhausted"
        ]

        self.logs["mysql-primary"] = [
            f"[{self.current_time - timedelta(minutes=1)}] [WARN] Max connections reached (1000/1000)",
            f"[{self.current_time - timedelta(minutes=1)}] [SLOW] Query time: 45s - SELECT * FROM orders o JOIN order_items oi WHERE o.user_id IN (SELECT ...)"
        ]

        self.traces.append({
            "trace_id": "xyz789",
            "start_time": self.current_time,
            "duration_ms": 30500,
            "spans": [
                {"service": "order-service", "operation": "GET /api/order/list", "duration_ms": 30500,
                 "status": "error", "error": "Connection timeout"}
            ]
        })

    # --- 场景6: SQL异常 (字段超长) ---
    def _inject_scenario_6_sql_exception(self):
        """故障: 业务代码提交了超长字段, 导致SQL执行异常"""
        self.metrics["order-service"]["golden_signals"]["error_rate_pct"] = 8.5

        self.logs["mysql-primary"] = [
            f"[{self.current_time}] [ERROR] Data too long for column 'user_address' at row 1",
            f"[{self.current_time}] [ERROR] SQL Statement: INSERT INTO orders (user_id, user_address, ...) VALUES (1001, 'This is an extremely long address that exceeds...')"
        ]

        self.logs["order-service"] = [
            f"[{self.current_time}] [ERROR] java.sql.SQLException: Data truncation: Data too long for column 'user_address'",
            f"[{self.current_time}] [ERROR] Request failed: POST /api/order/create - 500 Internal Server Error",
            f"[{self.current_time}] [WARN] Database schema mismatch detected: column max length is 255, but input was 512 characters"
        ]

        self.alerts.append({
            "time": self.current_time,
            "severity": "Warning",
            "source": "order-service",
            "message": "数据库写入异常次数激增, 过去5分钟发生230次"
        })


# 实例化可观测数据仓库
obs_data = ObservabilityDataStore()


# ==========================================
# Part 3: 工具定义 (Tools)
# ==========================================

@tool
def get_service_metrics(service_name: str) -> str:
    """获取服务的黄金指标(QPS, 延迟, 错误率)"""
    data = obs_data.metrics.get(service_name, {})
    return f"📊 Metrics for {service_name}:\n{data}"


@tool
def get_service_logs(service_name: str, lines: int = 10) -> str:
    """获取服务的最近日志"""
    logs = obs_data.logs.get(service_name, [])
    return f"📜 Recent logs for {service_name}:\n" + "\n".join(logs[-lines:])


@tool
def get_trace_details(service_name: str) -> str:
    """获取服务相关的调用链(Trace)数据"""
    traces = [t for t in obs_data.traces if any(s['service'] == service_name for s in t.get('spans', []))]
    if not traces:
        return f"No trace data found for {service_name}"
    return f"🔗 Trace data for {service_name}:\n{traces}"


@tool
def get_alerts(time_window_minutes: int = 30) -> str:
    """获取最近N分钟的告警"""
    cutoff = obs_data.current_time - timedelta(minutes=time_window_minutes)
    recent = [a for a in obs_data.alerts if a['time'] >= cutoff]
    return f"🚨 Alerts in last {time_window_minutes} min:\n{recent}"


@tool
def get_k8s_pod_status(pod_name: str) -> str:
    """获取K8s Pod的详细状态和事件"""
    status = obs_data.k8s_events.get(pod_name, {"status": "Running", "reason": "None"})
    return f"☸️  K8s Pod status for {pod_name}:\n{status}"


@tool
def get_dependency_chain(service_name: str) -> str:
    """获取服务的完整依赖链路(用于自上而下分析)"""
    chain = it_model.get_dependency_chain(service_name)
    return f"🔍 Dependency chain for {service_name}:\n{chain}"


@tool
def get_impact_analysis(component: str, component_type: str) -> str:
    """分析某个组件故障的影响范围(自下而上影响分析)"""
    impacts = it_model.get_impact_scope(component, component_type)
    return f"💥 Impact analysis for {component_type}:{component}:\n{impacts}"


@tool
def check_database_health(db_name: str) -> str:
    """检查数据库的连接数、慢查询、资源使用情况"""
    data = obs_data.metrics.get(db_name, {})
    logs = obs_data.logs.get(db_name, [])
    return f"🗄️  Database health for {db_name}:\nMetrics: {data}\nRecent logs: {logs}"


@tool
def search_knowledge_base(query: str) -> str:
    """从知识库中检索历史故障案例和SOP (RAG)"""
    if not retriever:
        return "❌ RAG system unavailable (no OpenAI API key)"
    docs = retriever.invoke(query)
    results = "\n\n---\n\n".join([d.page_content for d in docs])
    return f"📚 Knowledge base results:\n{results}"


# 工具分组
analysis_tools = [
    get_service_metrics,
    get_service_logs,
    get_trace_details,
    get_alerts,
    get_k8s_pod_status,
    get_dependency_chain,
    get_impact_analysis,
    check_database_health
]

rag_tools = [search_knowledge_base]


# ==========================================
# Part 4: RAG 知识库 (增强版)
# ==========================================

def build_knowledge_base():
    """构建包含6种故障场景SOP的向量知识库"""
    docs = [
        # 场景1: 索引缺失
        Document(
            page_content="""
故障现象: MySQL CPU飙升至95%+, 慢查询数量激增, 应用端查询超时
根因: 数据库索引被误删除, 导致全表扫描
影响: 查询接口延迟10倍以上, 部分请求超时失败
预案:
1. 【紧急止血】限流查询接口, 避免雪崩 (如降级查询功能或加缓存)
2. 【根因修复】立即重建缺失的索引: CREATE INDEX idx_create_time ON orders(create_time)
3. 【验证】观察慢查询日志, 确认索引生效, CPU恢复正常
4. 【预防】数据库操作加审批流程, 索引变更需要DBA Review
            """,
            metadata={"scenario": "database-index", "severity": "critical"}
        ),

        # 场景2: 调度任务停止
        Document(
            page_content="""
故障现象: 定时任务(CronJob)未按时执行, 业务方反馈报表未生成
根因: K8s CronJob的Pod被人为删除或Job被暂停
影响: 业务报表缺失, 影响决策和对账
预案:
1. 【确认状态】kubectl get cronjob -n <namespace> 检查任务状态
2. 【手动触发】kubectl create job --from=cronjob/<name> <job-name> 立即执行一次
3. 【恢复调度】如果Job被挂起, 执行 kubectl patch cronjob <name> -p '{"spec":{"suspend":false}}'
4. 【根因分析】检查GitOps配置或查看审计日志, 找到误操作来源
5. 【预防】关键任务加Webhook告警, 失败时通知到企业微信/钉钉
            """,
            metadata={"scenario": "scheduler-down", "severity": "warning"}
        ),

        # 场景3: 网络切换
        Document(
            page_content="""
故障现象: 服务间调用出现大量 Connection reset/timeout, 持续1-3分钟后恢复
根因: 核心交换机主备切换, 导致短暂网络中断
影响: 所有流量中断, 部分请求失败, 用户体验下降
预案:
1. 【确认切换】联系网络团队, 确认是否为计划内切换
2. 【观察恢复】交换机切换通常30秒内完成, 应用层重试机制会自动恢复
3. 【检查影响】查看调用链, 确认哪些服务受影响最严重
4. 【优化建议】为关键服务配置跨机房部署, 提升容灾能力
5. 【监控增强】在交换机上配置SNMP告警, 切换时提前通知
            """,
            metadata={"scenario": "network-failover", "severity": "critical"}
        ),

        # 场景4: 宿主机故障
        Document(
            page_content="""
故障现象: 多个Pod同时NotReady, K8s节点失联
根因: 物理宿主机硬件故障(如电源、主板), VM全部宕机
影响: 该主机上的所有服务不可用, 如果是单副本服务则完全中断
预案:
1. 【紧急扩容】如果服务只剩0/1副本, 立即扩容: kubectl scale deployment <name> --replicas=3
2. 【驱逐节点】kubectl drain <node> --ignore-daemonsets 将Pod调度到健康节点
3. 【联系硬件】通知IDC团队检修物理机
4. 【长期优化】关键服务配置反亲和性(PodAntiAffinity), 避免单点故障
5. 【监控】配置节点健康度监控, 提前发现硬盘/内存告警
            """,
            metadata={"scenario": "host-failure", "severity": "critical"}
        ),

        # 场景5: Pod NotReady (连接池满)
        Document(
            page_content="""
故障现象: Pod状态NotReady, Readiness probe失败, 日志显示数据库连接超时
根因: 数据库连接池耗尽(如慢SQL占住连接, 或并发突增), 健康检查拿不到连接
影响: 服务部分副本不可用, 响应时间拉长, 错误率上升
预案:
1. 【临时恢复】重启Pod释放死连接: kubectl rollout restart deployment <name>
2. 【扩容连接池】如果数据库支持, 临时调大max_connections (需评估DB承载能力)
3. 【定位慢SQL】在数据库执行 SHOW FULL PROCESSLIST 找到卡住的查询, kill掉
4. 【索引优化】如发现慢SQL是全表扫描, 参考"场景1索引缺失"处理
5. 【应用优化】调整HikariCP连接池配置: 增加超时时间, 或优化代码减少长连接
6. 【预防】配置慢查询告警(>1s), 定期Review慢SQL日志
            """,
            metadata={"scenario": "pod-not-ready-db-pool", "severity": "critical"}
        ),

            # 场景6: SQL异常 (字段超长)
            Document(
                page_content="""
    故障现象: 数据库写入失败, 应用日志报 "Data too long for column", 错误率上升
    根因: 业务代码和数据库表结构不匹配, 传入数据超过字段长度限制
    影响: 部分写入请求失败, 用户操作被阻塞
    预案:
    1. 【紧急降级】如果影响核心流程, 临时在应用层截断数据或返回友好错误
    2. 【修改表结构】评估后执行 ALTER TABLE orders MODIFY COLUMN user_address VARCHAR(512)
    3. 【代码修复】在应用层增加字段长度校验, 避免超长数据提交
    4. 【数据清洗】如果已有脏数据, 需要写脚本清理或修正
    5. 【预防】建立数据库变更校验机制, 新表/新字段需要与代码模型一致性检查
    6. 【监控】增加Schema变更告警, 所有DDL操作需要记录和审计
                """,
                metadata={"scenario": "sql-data-too-long", "severity": "warning"}
            ),

        # 通用故障排查方法论
        Document(
            page_content="""
【SRE故障排查黄金法则】
1. 遵循 "自上而下" 分析路径: 业务 -> 服务 -> 容器 -> 主机 -> 网络
2. 优先检查 "三板斧": 指标(Metrics) -> 日志(Logs) -> 调用链(Traces)
3. 关联分析: 时间维度对齐 (告警发生时间 vs 变更时间 vs 日志时间)
4. 影响面评估: 使用 get_impact_analysis 识别爆炸半径
5. 止血优先: 先恢复服务, 再深入分析根因
6. 文档归档: 每次故障后更新Runbook, 沉淀到知识库
            """,
            metadata={"scenario": "general", "severity": "info"}
        )
    ]

    try:
        model_path = "./all-MiniLM-L6-v2"
        embeddings = HuggingFaceEmbeddings(
            model_name=model_path  # 轻量级预训练嵌入模型，适合本地运行
        )
        vectorstore = FAISS.from_documents(docs, embeddings)
        return vectorstore.as_retriever(search_kwargs={"k": 3})
    except Exception as e:
        print(f"⚠️  RAG setup failed: {e}")
        print("💡 Tip: Set OPENAI_API_KEY environment variable to enable RAG")
        return None

retriever = build_knowledge_base()

# ==========================================
# Part 5: 多智能体系统 (Specialized Agents)
# ==========================================

class AgentState(TypedDict):
    """全局状态"""
    messages: Annotated[List[BaseMessage], operator.add]
    scenario_description: str  # 用户输入的故障描述
    analysis_report: str  # 侦探的分析报告
    action_plan: str  # 顾问的执行预案
    current_agent: str  # 当前激活的Agent

# 初始化 LLM
load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
llm = ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key=deepseek_api_key,
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.3
)

# --- Agent 1: Coordinator (协调者) ---
# 职责: 接收故障描述, 分析故障类型, 路由到专家Agent

def coordinator_node(state: AgentState):
    """协调者: 分析故障现象, 决定调用哪个专家"""
    messages = state["messages"]

    system_prompt = """你是AIOps系统的故障协调专家。
你的任务是:
1. 阅读用户的故障描述
2. 初步判断故障可能属于哪个领域 (数据库/网络/K8s/应用)
3. 决定需要调用哪些诊断工具进行初步信息收集

可用工具:
- get_alerts: 查看最近告警
- get_service_metrics: 查看服务指标
- get_service_logs: 查看服务日志

请先调用这些工具收集基础信息, 然后给出初步判断。
"""

    coordinator_llm = llm.bind_tools([get_alerts, get_service_metrics, get_service_logs])
    response = coordinator_llm.invoke([SystemMessage(content=system_prompt)] + messages)

    return {"messages": [response], "current_agent": "coordinator"}

# --- Agent 2: Detective (侦探专家) ---
# 职责: 深度分析根因

def detective_node(state: AgentState):
    """侦探专家: 自上而下分析根因"""
    messages = state["messages"]

    system_prompt = """你是高级SRE根因分析专家。

【分析策略】
1. 从告警和指标中识别异常服务/组件
2. 使用 get_dependency_chain 查看服务的完整依赖栈
3. 逐层向下检查: Service -> Pod -> Database/下游服务
4. 如果发现Pod异常, 使用 get_k8s_pod_status 查看详情
5. 如果日志提到数据库, 使用 check_database_health 深入分析
6. 使用 get_trace_details 查看调用链, 定位慢响应环节

【输出要求】
最终输出一份简洁的《故障根因分析报告》, 包含:
- 故障现象总结
- 根本原因 (Root Cause)
- 影响范围 (Impact Scope)
"""

    detective_llm = llm.bind_tools(analysis_tools)
    response = detective_llm.invoke([SystemMessage(content=system_prompt)] + messages)

    return {"messages": [response], "current_agent": "detective"}

# --- Agent 3: Advisor (预案顾问) ---
# 职责: 基于根因分析, 结合RAG推荐预案

def advisor_node(state: AgentState):
    """预案顾问: 给出修复建议"""
    messages = state["messages"]

    system_prompt = """你是故障修复预案专家。

【工作流程】
1. 阅读上游Detective Agent的根因分析报告
2. 使用 search_knowledge_base 工具, 根据根因关键词搜索历史案例和SOP
3. 结合当前环境的实际情况, 生成可执行的《故障修复预案》

【预案格式】
## 故障修复预案

### 1. 紧急止血措施 (立即执行)
- [ ] 步骤1: ...
- [ ] 步骤2: ...

### 2. 根因修复措施
- [ ] 步骤1: ...
- [ ] 步骤2: ...

### 3. 验证与恢复
- [ ] 验证指标: ...
- [ ] 回滚方案: ...

### 4. 长期优化建议
- 预防措施: ...
- 监控增强: ...
"""

    advisor_llm = llm.bind_tools(rag_tools)
    response = advisor_llm.invoke([SystemMessage(content=system_prompt)] + messages)

    return {"messages": [response], "current_agent": "advisor"}

# --- Tool Execution Nodes ---
coordinator_tool_node = ToolNode([get_alerts, get_service_metrics, get_service_logs])
detective_tool_node = ToolNode(analysis_tools)
advisor_tool_node = ToolNode(rag_tools)

# ==========================================
# Part 6: LangGraph 工作流编排
# ==========================================

def should_continue_coordinator(state: AgentState):
    """协调者决策: 是否需要继续调用工具, 或转交给侦探"""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "coordinator_tools"
    return "detective"

def should_continue_detective(state: AgentState):
    """侦探决策: 是否需要继续调用工具, 或转交给顾问"""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "detective_tools"
    return "advisor"

def should_continue_advisor(state: AgentState):
    """顾问决策: 是否需要调用RAG, 或结束流程"""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "advisor_tools"
    return END

# 构建工作流图
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("coordinator", coordinator_node)
workflow.add_node("coordinator_tools", coordinator_tool_node)
workflow.add_node("detective", detective_node)
workflow.add_node("detective_tools", detective_tool_node)
workflow.add_node("advisor", advisor_node)
workflow.add_node("advisor_tools", advisor_tool_node)

# 设置入口
workflow.set_entry_point("coordinator")

# 定义边
workflow.add_conditional_edges(
    "coordinator",
    should_continue_coordinator,
    {"coordinator_tools": "coordinator_tools", "detective": "detective"}
)
workflow.add_edge("coordinator_tools", "coordinator")

workflow.add_conditional_edges(
    "detective",
    should_continue_detective,
    {"detective_tools": "detective_tools", "advisor": "advisor"}
)
workflow.add_edge("detective_tools", "detective")

workflow.add_conditional_edges(
    "advisor",
    should_continue_advisor,
    {"advisor_tools": "advisor_tools", END: END}
)
workflow.add_edge("advisor_tools", "advisor")

# 编译图
app = workflow.compile()

# ==========================================
# Part 7: 场景测试与可视化
# ==========================================

def print_separator(title=""):
    """打印分隔线"""
    print(f"\n{'=' * 80}")
    if title:
        print(f"  {title}")
        print(f"{'=' * 80}")

def run_scenario_test(scenario_id: int, description: str):
    """运行单个故障场景测试"""
    print_separator(f"🎯 场景 {scenario_id}: {description}")

    # 注入故障
    obs_data.reset_to_normal()
    obs_data.inject_scenario(scenario_id)

    # 构造输入
    initial_input = {
        "messages": [HumanMessage(content=f"告警触发: {description}. 请分析原因并给出处理建议。")],
        "scenario_description": description,
        "analysis_report": "",
        "action_plan": "",
        "current_agent": ""
    }

    # 流式执行
    step_count = 0
    for event in app.stream(initial_input):
        for node_name, node_data in event.items():
            step_count += 1
            print(f"\n[Step {step_count}] Node: {node_name}")

            last_msg = node_data["messages"][-1]

            if isinstance(last_msg, AIMessage):
                if last_msg.tool_calls:
                    # 打印工具调用
                    for tool_call in last_msg.tool_calls:
                        print(f"  🔧 Tool: {tool_call['name']}")
                        print(f"      Args: {tool_call['args']}")
                else:
                    # 打印AI回复
                    content = last_msg.content
                    if len(content) > 500:
                        print(f"  💬 Response: {content[:500]}...")
                    else:
                        print(f"  💬 Response: {content}")
            elif hasattr(last_msg, 'content'):
                # 工具返回结果
                tool_result = last_msg.content
                if len(str(tool_result)) > 300:
                    print(f"  📦 Tool Result: {str(tool_result)[:300]}...")
                else:
                    print(f"  📦 Tool Result: {tool_result}")

    print_separator("✅ 场景分析完成")

# ==========================================
# Part 8: 主程序入口
# ==========================================

def main():
    """主程序: 依次运行6种故障场景"""

    print("""
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║     🤖 AIOps Multi-Agent Fault Analysis System v2.0             ║
║                                                                  ║
║     基于 LangChain 1.0 + LangGraph + RAG                         ║
║     覆盖6大故障场景的智能运维系统                                 ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
    """)

    scenarios = [
        (1, "数据库索引缺失导致CPU飙升, order-service查询超时"),
        (2, "定时任务daily-report-job未执行, 业务报表缺失"),
        (3, "核心交换机sw-core-01故障切换, 服务间调用异常"),
        (4, "宿主机host-esx-01断电, 多个K8s节点失联"),
        (5, "order-service的Pod状态NotReady, 数据库连接池满"),
        (6, "数据库写入失败, 字段超长错误"),
    ]

    print("\n📋 可用场景列表:")
    for sid, desc in scenarios:
        print(f"  [{sid}] {desc}")

    # 交互式选择场景
    print("\n" + "=" * 80)
    user_input = input("请输入要测试的场景编号 (1-6), 或输入 'all' 测试所有场景, 或按Enter测试场景5: ").strip()

    if user_input.lower() == 'all':
        # 测试所有场景
        for scenario_id, description in scenarios:
            run_scenario_test(scenario_id, description)
            print("\n" + "🔄 准备下一个场景...\n")
            import time
            time.sleep(2)
    elif user_input.isdigit() and 1 <= int(user_input) <= 6:
        # 测试单个场景
        scenario_id = int(user_input)
        description = scenarios[scenario_id - 1][1]
        run_scenario_test(scenario_id, description)
    else:
        # 默认测试场景5 (Pod NotReady)
        print("▶️ 运行默认场景: 场景5")
        run_scenario_test(5, scenarios[4][1])

    print("\n" + "=" * 80)
    print("🎉 系统演示完成!")
    print("\n💡 系统特性总结:")
    print("  ✅ IT层次模型: 7层架构 (物理 -> 虚拟 -> K8s -> 中间件 -> 应用 -> API -> 业务)")
    print("  ✅ 多智能体协作: Coordinator -> Detective -> Advisor")
    print("  ✅ 工具调用: 8个核心工具覆盖Metrics/Logs/Traces/K8s/CMDB")
    print("  ✅ RAG增强: 知识库存储6种故障场景的SOP")
    print("  ✅ 自上而下分析: 遵循业务影响 -> 服务 -> 基础设施的排查路径")
    print("  ✅ 自下而上影响: 评估基础设施故障对业务的爆炸半径")

if __name__ == "__main__":
    # 设置环境变量 (如果没有会有提示, 但不影响演示)
    if not os.environ.get("OPENAI_API_KEY"):
        print("⚠️  警告: 未检测到 OPENAI_API_KEY 环境变量")
        print("   系统将使用Mock模式运行 (RAG功能受限)")
        print("   如需完整体验, 请设置: export OPENAI_API_KEY='your-key'\n")

    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 用户中断, 系统退出")
    except Exception as e:
        print(f"\n❌ 系统错误: {e}")
        import traceback
        traceback.print_exc()