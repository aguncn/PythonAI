import json
import os
from typing import Dict, List, Any


class ObservabilityDataLoader:
    """可观测数据加载器（支持文件读取和关联索引）"""

    def __init__(self, data_dir: str = "observability_data", metadata_path: str = "metadata.json",
                 plan_path: str = "failure_plans.json"):
        self.data_dir = data_dir
        self.metadata_path = metadata_path
        self.plan_path = plan_path

        # 加载所有数据
        self.metadata = self._load_metadata()
        self.observability_data = self._load_observability_data()
        self.failure_plans = self._load_failure_plans()

        # 构建关联索引（加速智能体查询）
        self.indexes = self._build_indexes()

    def _load_metadata(self) -> Dict[str, Any]:
        """加载基础元数据"""
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_observability_data(self) -> Dict[str, List[Any]]:
        """加载所有可观测数据"""
        data_files = [
            "url_metrics.json", "interface_metrics.json", "service_logs.json",
            "host_resources.json", "trace_data.json", "alerts.json"
        ]
        observability_data = {}

        for filename in data_files:
            file_path = os.path.join(self.data_dir, filename)
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"可观测数据文件缺失：{file_path}")

            with open(file_path, "r", encoding="utf-8") as f:
                observability_data[filename.split(".")[0]] = json.load(f)

        return observability_data

    def _load_failure_plans(self) -> List[Dict[str, Any]]:
        """加载故障预案知识库"""
        file_path = os.path.join(self.data_dir, self.plan_path)
        with open(file_path, "r", encoding="utf-8") as f:
            plans = json.load(f)
        return plans

    def _build_indexes(self) -> Dict[str, Dict[str, Any]]:
        """构建关联索引"""
        indexes = {
            "trace_id_index": {},  # trace_id → 关联的日志、调用链、告警
            "service_id_index": {},  # service_id → 关联的所有数据
            "host_id_index": {},  # host_id → 关联的资源、服务、日志
            "ip_index": {}  # ip → 关联的服务、主机、指标
        }

        # 1. trace_id索引（核心关联键）
        for log in self.observability_data.get("service_logs", []):
            trace_id = log["trace_id"]
            if trace_id not in indexes["trace_id_index"]:
                indexes["trace_id_index"][trace_id] = {"logs": [], "traces": [], "alerts": []}
            indexes["trace_id_index"][trace_id]["logs"].append(log)

        for trace in self.observability_data.get("trace_data", []):
            trace_id = trace["trace_id"]
            if trace_id not in indexes["trace_id_index"]:
                indexes["trace_id_index"][trace_id] = {"logs": [], "traces": [], "alerts": []}
            indexes["trace_id_index"][trace_id]["traces"].append(trace)

        for alert in self.observability_data.get("alerts", []):
            trace_id = alert["trace_id"]
            if trace_id not in indexes["trace_id_index"]:
                indexes["trace_id_index"][trace_id] = {"logs": [], "traces": [], "alerts": []}
            indexes["trace_id_index"][trace_id]["alerts"].append(alert)

        # 2. service_id索引
        for service_id in [s["service_id"] for s in self.metadata["services"]]:
            indexes["service_id_index"][service_id] = {
                "url_metrics": [m for m in self.observability_data.get("url_metrics", []) if
                                m["service_id"] == service_id],
                "interface_metrics": [m for m in self.observability_data.get("interface_metrics", []) if
                                      m["service_id"] == service_id],
                "logs": [l for l in self.observability_data.get("service_logs", []) if l["service_id"] == service_id],
                "traces": [t for t in self.observability_data.get("trace_data", []) if t["service_id"] == service_id],
                "alerts": [a for a in self.observability_data.get("alerts", []) if a.get("service_id") == service_id]
            }

        # 3. host_id索引
        for host_id in [h["host_id"] for h in self.metadata["hosts"]]:
            indexes["host_id_index"][host_id] = {
                "resources": next(
                    (r for r in self.observability_data.get("host_resources", []) if r["host_id"] == host_id), None),
                "logs": [l for l in self.observability_data.get("service_logs", []) if l["host_id"] == host_id],
                "alerts": [a for a in self.observability_data.get("alerts", []) if a.get("host_id") == host_id],
                "services": [s for s in self.metadata["services"] if host_id in s["host_ids"]]
            }

        # 4. IP索引
        all_ips = set()
        for service in self.metadata["services"]:
            all_ips.update(service["ip_list"])
        for host in self.metadata["hosts"]:
            all_ips.add(host["ip"])

        for ip in all_ips:
            indexes["ip_index"][ip] = {
                "service": next((s for s in self.metadata["services"] if ip in s["ip_list"]), None),
                "host": next((h for h in self.metadata["hosts"] if h["ip"] == ip), None),
                "metrics": [m for m in self.observability_data.get("url_metrics", []) if m["ip"] == ip]
            }

        return indexes

    def get_data_by_trace_id(self, trace_id: str) -> Dict[str, Any]:
        """通过trace_id获取关联数据"""
        return self.indexes["trace_id_index"].get(trace_id, {})

    def get_data_by_service_id(self, service_id: str) -> Dict[str, Any]:
        """通过service_id获取关联数据"""
        return self.indexes["service_id_index"].get(service_id, {})

    def get_data_by_host_id(self, host_id: str) -> Dict[str, Any]:
        """通过host_id获取关联数据"""
        return self.indexes["host_id_index"].get(host_id, {})

    def get_alert_aggregation_by_time_window(self, start_time: str, end_time: str) -> List[Dict[str, Any]]:
        """按时间窗口聚合告警数据"""
        alerts = self.observability_data.get("alerts", [])
        return [a for a in alerts if start_time]

    def get_failure_plan_by_code(self, failure_code: str) -> Dict[str, Any]:
        """通过故障编码获取预案"""
        return next((p for p in self.failure_plans if p["failure_code"] == failure_code), None)

    def get_all_failure_types(self) -> List[Dict[str, Any]]:
        """获取所有故障类型（用于根因匹配）"""
        return [{"failure_code": p["failure_code"], "failure_type": p["failure_type"],
                 "features": p["failure_features"]} for p in self.failure_plans]

# 测试加载
if __name__ == "__main__":
    loader = ObservabilityDataLoader()
    print("数据加载完成！")
    print(f"元数据包含服务数：{len(loader.metadata['services'])}")
    print(f"可观测数据包含告警数：{len(loader.observability_data['alerts'])}")
    print(f"故障预案数：{len(loader.failure_plans)}")

    # 测试关联查询
    sample_trace_id = loader.observability_data["service_logs"][0]["trace_id"]
    related_data = loader.get_data_by_trace_id(sample_trace_id)
    print(f"\nTraceID {sample_trace_id} 关联数据：")
    print(f" - 日志数：{len(related_data.get('logs', []))}")
    print(f" - 调用链数：{len(related_data.get('traces', []))}")
    print(f" - 告警数：{len(related_data.get('alerts', []))}")