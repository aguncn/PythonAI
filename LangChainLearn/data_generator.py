import json
import random
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Any
import os


class SecFinanceDataGenerator:
    """证券金融场景可观测数据生成器（完整运行版）"""

    def __init__(self, metadata_path: str = "metadata.json"):
        # 加载基础元数据（添加异常处理）
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"基础元数据文件缺失：{metadata_path}，请先创建该文件")

        # 提取基础信息（确保字段存在）
        self.services = self.metadata.get("services", [])
        self.hosts = self.metadata.get("hosts", [])
        self.switches = self.metadata.get("switches", [])

        # 校验核心元数据非空
        if not self.services:
            raise ValueError("metadata.json中services字段不能为空")
        if not self.hosts:
            raise ValueError("metadata.json中hosts字段不能为空")

        # 金融场景特有配置（补充完整故障场景）
        self.business_urls = {
            "S001": ["/api/trade/order", "/api/trade/cancel", "/api/trade/query", "/api/trade/settle"],
            "S002": ["/api/market/quote", "/api/market/index", "/api/market/trend"],
            "S003": ["/api/risk/check", "/api/risk/limit", "/api/risk/alert"],
            "S004": ["/api/settle/daily", "/api/settle/reconcile", "/api/settle/query"],
            "S005": ["/api/db/query", "/api/db/write", "/api/db/transaction"],
            "S006": ["/api/cache/get", "/api/cache/set", "/api/cache/delete"]
        }

        self.failure_scenarios = {
            "F001": {
                "name": "删除业务数据库的索引",
                "service_ids": ["S005"],
                "impact_services": ["S001", "S003", "S004"],
                "features": ["查询时延>500ms", "成功率", "慢查询日志", "CPU使用率>85%"]
            },
            "F002": {
                "name": "关闭某个调度实例",
                "service_ids": ["S004"],
                "impact_services": ["S001"],
                "features": ["定时任务未执行", "清算数据延迟", "调度告警"]
            },
            "F003": {
                "name": "交换机发生切换",
                "service_ids": [],
                "switch_ids": ["SW001"],
                "impact_services": ["S001", "S002"],
                "features": ["网络时延>200ms", "丢包率>5%", "跨网段通信异常"]
            },
            "F004": {
                "name": "宿主机发生故障",
                "host_ids": ["H001"],
                "impact_services": ["S001"],
                "features": ["主机无响应", "VM失联", "服务端口不可达"]
            },
            "F005": {
                "name": "K8s的pod部分状态不是ready",
                "service_ids": ["S001"],
                "impact_services": ["S001"],
                "features": ["Pod状态NotReady", "连接池满", "内存溢出", "请求失败率>30%"]
            },
            "F006": {
                "name": "数据库语句执行异常",
                "service_ids": ["S005"],
                "impact_services": ["S001", "S003"],
                "features": ["SQL语法错误", "字段超长", "类型不匹配", "错误率>40%"]
            }
        }

        # 创建输出目录（确保目录存在）
        self.output_dir = "observability_data"
        os.makedirs(self.output_dir, exist_ok=True)

    def _generate_trace_id(self) -> str:
        """生成全局唯一trace_id（符合金融级追踪标准）"""
        return f"TRACE-{uuid.uuid4().hex.upper()[:16]}"

    def _get_service_info(self, service_id: str) -> Dict[str, Any]:
        """根据service_id获取服务信息（添加默认值）"""
        return next(
            (s for s in self.services if s.get("service_id") == service_id),
            {"service_id": "UNKNOWN", "service_name": "未知服务", "ip_list": ["127.0.0.1"], "host_ids": ["UNKNOWN"],
             "business_domain": "未知"}
        )

    def _get_host_info(self, host_id: str) -> Dict[str, Any]:
        """根据host_id获取主机信息（添加默认值）"""
        return next(
            (h for h in self.hosts if h.get("host_id") == host_id),
            {"host_id": "UNKNOWN", "host_name": "未知主机", "ip": "127.0.0.1", "switch_id": "UNKNOWN", "vm_list": []}
        )

    def _generate_time_series(self, start_ts: datetime, points: int = 60, base_value: float = 50,
                              fluctuation_range: tuple = (0, 20), failure: bool = False,
                              failure_range: tuple = (80, 100)) -> List[Dict[str, Any]]:
        """生成时序指标数据（修复参数名、添加边界判断）"""
        if points  == 0:
            points = 60  # 避免生成空时序数据

        data = []
        for i in range(points):
            ts = start_ts + timedelta(minutes=i)
            # 故障逻辑：30%时间点后触发故障
            if failure and i > int(points * 0.3):
                value = random.uniform(*failure_range)
            else:
                value = base_value + random.uniform(*fluctuation_range)

            # 确保指标值合理（如百分比不超过100）
            if "cpu" in str(base_value) or "memory" in str(base_value) or "usage" in str(base_value):
                value = min(value, 100.0)
                value = max(value, 0.0)

            data.append({
                "timestamp": ts.isoformat(),
                "value": round(value, 2),
                "unit": "%" if any(keyword in str(base_value).lower() for keyword in
                                   ["cpu", "memory", "disk", "usage", "loss"]) else "ms" if base_value else "count"
            })
            return data

    def generate_observability_data(self, failure_code: str = None) -> None:
        """生成完整可观测数据并落地为文件（修复所有逻辑漏洞）"""
        start_ts = datetime.now() - timedelta(hours=2)
        failure_info = self.failure_scenarios.get(failure_code) if failure_code else None

        # 1. 关键URL指标（url_metrics.json）- 补全所有服务的URL
        url_metrics = []
        for service in self.services:
            service_id = service.get("service_id")
            service_name = service.get("service_name")
            ip_list = service.get("ip_list", ["127.0.0.1"])
            ip = random.choice(ip_list)
            business_domain = service.get("business_domain")

            # 获取当前服务的业务URL（无则使用默认）
            urls = self.business_urls.get(service_id, [f"/api/{service_id.lower()}/default"])

            for url in urls:
                # 判断是否受故障影响
                affected = False
                if failure_info:
                    # 服务直接故障或被影响
                    if service_id in failure_info.get("service_ids", []) or service_id in failure_info.get(
                            "impact_services", []):
                        affected = True

                # 生成状态码（故障时500概率提升）
                status = 500 if affected and random.random() > 0.4 else 200
                # 生成响应时间（故障时显著增加）
                response_time = random.uniform(500, 2000) if affected else random.uniform(50, 300)

                url_metrics.append({
                    "url": url,
                    "service_id": service_id,
                    "service_name": service_name,
                    "ip": ip,
                    "timestamp": (start_ts + timedelta(minutes=random.randint(0, 120))).isoformat(),
                    "status_code": status,
                    "response_time_ms": round(response_time, 2),
                    "request_count": random.randint(100, 1000) if not affected else random.randint(50, 300),
                    "business_domain": business_domain
                })

        # 2. 接口黄金指标（interface_metrics.json）- 修复成功率判断条件
        interface_metrics = []
        for service in self.services:
            service_id = service.get("service_id")
            service_name = service.get("service_name")
            ip_list = service.get("ip_list", ["127.0.0.1"])
            ip = random.choice(ip_list)

            # 判断是否受故障影响
            affected = False
            if failure_info:
                if service_id in failure_info.get("service_ids", []) or service_id in failure_info.get(
                        "impact_services", []):
                    affected = True

            interface_metrics.append({
                "service_id": service_id,
                "service_name": service_name,
                "ip": ip,
                "time_window": "1min",
                "request_count": self._generate_time_series(
                    start_ts, base_value=500, failure=affected, failure_range=(100, 300)
                ),
                "latency": self._generate_time_series(
                    start_ts, base_value=100, failure=affected, failure_range=(500, 2000)
                ),
                "success_rate": self._generate_time_series(
                    start_ts, base_value=99.5, fluctuation_range=(-0.5, 0.5),
                    failure=affected, failure_range=(50, 80)
                )
            })

        # 3. 服务日志（service_logs.json）- 补全所有故障场景的日志模板
        service_logs = []
        log_templates = {
            "F001": "[{service_name}] Slow query detected: SELECT * FROM {table} WHERE {condition} (missing index {index}) | trace_id={trace_id}",
            "F002": "[{service_name}] Scheduler instance {instance} offline, task {task} not executed | trace_id={trace_id}",
            "F003": "[{service_name}] Network timeout when connecting to {dest_ip}:{port} (switch {switch_id} switched) | trace_id={trace_id}",
            "F004": "[{service_name}] Host {host_name} unreachable, VM {vm} disconnected | trace_id={trace_id}",
            "F005": "[{service_name}] Pod {pod_name} not ready: database connection pool exhausted (current:{current}, max:{max}) | trace_id={trace_id}",
            "F006": "[{service_name}] SQL execute error: {error_type} (value: {value}) | trace_id={trace_id}"
        }

        # 补充日志模板的动态参数
        log_params = {
            "tables": ["trade_order", "user_account", "risk_limit", "settle_record", "market_quote"],
            "conditions": ["user_id = ?", "order_id = ?", "trade_date = ?", "risk_level = ?"],
            "indexes": ["idx_user_id", "idx_order_id", "idx_trade_date", "idx_risk_level"],
            "instances": ["settle-scheduler-01", "trade-scheduler-01", "risk-scheduler-01"],
            "tasks": ["daily_settle", "risk_check", "data_sync", "order_clean"],
            "error_types": ["Data truncation", "SQL syntax error", "Column not found", "Type mismatch"],
            "pod_prefixes": ["trade-core", "market-data", "risk-control", "settlement"]
        }

        for service in self.services:
            service_id = service.get("service_id")
            service_name = service.get("service_name")
            host_ids = service.get("host_ids", ["UNKNOWN"])
            host_id = random.choice(host_ids)
            host_info = self._get_host_info(host_id)
            host_name = host_info.get("host_name")
            vm_list = host_info.get("vm_list", [])
            vm = random.choice(vm_list) if vm_list else "VM_UNKNOWN"

            # 判断是否受故障影响
            affected = False
            if failure_info:
                if service_id in failure_info.get("service_ids", []) or service_id in failure_info.get(
                        "impact_services", []):
                    affected = True

            # 非故障服务减少日志量（30%概率生成）
            if not affected and random.random() > 0.3:
                continue

            # 生成日志
            trace_id = self._generate_trace_id()
            log_level = "ERROR" if affected else "INFO"

            if affected and failure_code in log_templates:
                # 故障日志（填充动态参数）
                template = log_templates[failure_code]
                if failure_code == "F001":
                    content = template.format(
                        service_name=service_name, trace_id=trace_id,
                        table=random.choice(log_params["tables"]),
                        condition=random.choice(log_params["conditions"]),
                        index=random.choice(log_params["indexes"])
                    )
                elif failure_code == "F002":
                    content = template.format(
                        service_name=service_name, trace_id=trace_id,
                        instance=random.choice(log_params["instances"]),
                        task=random.choice(log_params["tasks"])
                    )
                elif failure_code == "F003":
                    switch_id = failure_info.get("switch_ids", ["UNKNOWN"])[0]
                    dest_service_id = random.choice(failure_info.get("impact_services", [service_id]))
                    dest_service = self._get_service_info(dest_service_id)
                    dest_ip = random.choice(dest_service.get("ip_list", ["127.0.0.1"]))
                    dest_port = dest_service.get("port", 80)
                    content = template.format(
                        service_name=service_name, trace_id=trace_id,
                        dest_ip=dest_ip, port=dest_port, switch_id=switch_id
                    )
                elif failure_code == "F004":
                    content = template.format(
                        service_name=service_name, trace_id=trace_id,
                        host_name=host_name, vm=vm
                    )
                elif failure_code == "F005":
                    content = template.format(
                        service_name=service_name, trace_id=trace_id,
                        pod_name=f"{random.choice(log_params['pod_prefixes'])}-pod-{random.randint(1000, 9999)}",
                        current=100, max=100
                    )
                elif failure_code == "F006":
                    content = template.format(
                        service_name=service_name, trace_id=trace_id,
                        error_type=random.choice(log_params["error_types"]),
                        value=random.uniform(1000000, 9999999)
                    )
                else:
                    content = f"[{service_name}] 未知故障 | trace_id={trace_id}"
            else:
                # 正常日志
                content = f"[{service_name}] 正常业务处理完成，请求ID：{uuid.uuid4().hex[:8]} | trace_id={trace_id}"

            service_logs.append({
                "log_id": f"LOG-{uuid.uuid4().hex[:12].upper()}",
                "service_id": service_id,
                "service_name": service_name,
                "host_id": host_id,
                "host_ip": host_info.get("ip", "127.0.0.1"),
                "trace_id": trace_id,
                "timestamp": (start_ts + timedelta(minutes=random.randint(0, 120))).isoformat(),
                "log_level": log_level,
                "content": content,
                "business_domain": service.get("business_domain", "未知"),
                "log_type": "business" if "api" in content else "system"
            })

        # 4. 主机资源指标（host_resources.json）- 补全所有主机的指标
        host_resources = []
        for host in self.hosts:
            host_id = host.get("host_id")
            host_name = host.get("host_name")
            ip = host.get("ip", "127.0.0.1")
            switch_id = host.get("switch_id", "UNKNOWN")

            # 判断主机是否受故障影响
            affected = False
            if failure_info:
                # 主机直接故障
                if host_id in failure_info.get("host_ids", []):
                    affected = True
                # 交换机故障影响
                elif failure_info.get("switch_ids") and switch_id in failure_info.get("switch_ids", []):
                    affected = True
                # 服务故障影响（主机上的服务故障）
                elif failure_info.get("service_ids"):
                    for s_id in failure_info.get("service_ids", []):
                        s_info = self._get_service_info(s_id)
                        if host_id in s_info.get("host_ids", []):
                            affected = True
                            break

            host_resources.append({
                "host_id": host_id,
                "host_name": host_name,
                "ip": ip,
                "switch_id": switch_id,
                "cpu_usage": self._generate_time_series(
                    start_ts, base_value=30, failure=affected, failure_range=(80, 95)
                ),
                "memory_usage": self._generate_time_series(
                    start_ts, base_value=40, failure=affected, failure_range=(85, 98)
                ),
                "disk_usage": self._generate_time_series(
                    start_ts, base_value=20, failure=affected, failure_range=(70, 85)
                ),
                "network_latency": self._generate_time_series(
                    start_ts, base_value=20,
                    failure=affected and failure_info.get("switch_ids") is not None,
                    failure_range=(200, 500)
                ),
                "network_loss": self._generate_time_series(
                    start_ts, base_value=0.1, fluctuation_range=(0, 0.2),
                    failure=affected and failure_info.get("switch_ids") is not None,
                    failure_range=(5, 15)
                ),
                "disk_io_util": self._generate_time_series(
                    start_ts, base_value=15, failure=affected, failure_range=(60, 80)
                )
            })

        # 5. 调用链数据（trace_data.json）- 补全依赖服务的调用链
        trace_data = []
        for service in self.services:
            service_id = service.get("service_id")
            service_name = service.get("service_name")
            ip_list = service.get("ip_list", ["127.0.0.1"])
            ip = random.choice(ip_list)
            host_ids = service.get("host_ids", ["UNKNOWN"])
            host_id = random.choice(host_ids)
            dependency_services = service.get("dependency_services", [])
            business_domain = service.get("business_domain", "未知")
            critical_level = service.get("critical_level", "P2")

            # 无依赖服务则跳过（避免空调用链）
            if not dependency_services and random.random() > 0.5:
                continue

            # 判断是否受故障影响
            affected = False
            if failure_info:
                if service_id in failure_info.get("service_ids", []) or service_id in failure_info.get(
                        "impact_services", []):
                    affected = True

            # 生成调用链
            trace_id = self._generate_trace_id()
            parent_span_id = f"SPAN-{uuid.uuid4().hex[:10].upper()}"
            start_time = (start_ts + timedelta(minutes=random.randint(0, 120))).isoformat()

            # 父span（当前服务）
            parent_duration = round(random.uniform(1000, 5000)) if affected else round(random.uniform(50, 300))
            trace_data.append({
                "trace_id": trace_id,
                "span_id": parent_span_id,
                "parent_span_id": None,
                "service_id": service_id,
                "service_name": service_name,
                "ip": ip,
                "host_id": host_id,
                "operation": random.choice(self.business_urls.get(service_id, ["/api/default"])),
                "start_time": start_time,
                "duration_ms": parent_duration,
                "status": "ERROR" if affected else "SUCCESS",
                "tags": {
                    "business_domain": business_domain,
                    "critical_level": critical_level,
                    "user_type": random.choice(["retail", "institutional"]),
                    "region": random.choice(["north", "south", "east", "west"])
                },
                "events": [
                    {
                        "name": "start",
                        "timestamp": start_time,
                        "attributes": {"message": "operation started"}
                    },
                    {
                        "name": "end",
                        "timestamp": (datetime.fromisoformat(start_time) + timedelta(
                            milliseconds=parent_duration)).isoformat(),
                        "attributes": {"message": "operation completed"}
                    }
                ]
            })

            # 子span（依赖服务）
            for dep_service_id in dependency_services:
                dep_service = self._get_service_info(dep_service_id)
                dep_service_name = dep_service.get("service_name")
                dep_ip = random.choice(dep_service.get("ip_list", ["127.0.0.1"]))
                dep_host_id = random.choice(dep_service.get("host_ids", ["UNKNOWN"]))
                dep_affected = False

                # 判断依赖服务是否受故障影响
                if failure_info:
                    if dep_service_id in failure_info.get("service_ids", []) or dep_service_id in failure_info.get(
                            "impact_services", []):
                        dep_affected = True

                # 子span开始时间（晚于父span 20ms）
                dep_start_time = (datetime.fromisoformat(start_time) + timedelta(milliseconds=20)).isoformat()
                dep_duration = round(random.uniform(800, 4000)) if dep_affected else round(random.uniform(30, 200))

                trace_data.append({
                    "trace_id": trace_id,
                    "span_id": f"SPAN-{uuid.uuid4().hex[:10].upper()}",
                    "parent_span_id": parent_span_id,
                    "service_id": dep_service_id,
                    "service_name": dep_service_name,
                    "ip": dep_ip,
                    "host_id": dep_host_id,
                    "operation": random.choice(self.business_urls.get(dep_service_id, ["/api/default"])),
                    "start_time": dep_start_time,
                    "duration_ms": dep_duration,
                    "status": "ERROR" if dep_affected else "SUCCESS",
                    "tags": {
                        "business_domain": dep_service.get("business_domain", "未知"),
                        "critical_level": dep_service.get("critical_level", "P2"),
                        "dependency_type": "direct"
                    },
                    "events": [
                        {
                            "name": "start",
                            "timestamp": dep_start_time,
                            "attributes": {"message": "dependency call started"}
                        },
                        {
                            "name": "end",
                            "timestamp": (datetime.fromisoformat(dep_start_time) + timedelta(
                                milliseconds=dep_duration)).isoformat(),
                            "attributes": {"message": "dependency call completed"}
                        }
                    ]
                })

        # 6. 告警数据（alerts.json）- 确保每个告警都有关联键
        alerts = []
        alert_templates = {
            "F001": "[{service_name}] 数据库查询时延超标（当前{value}ms，阈值500ms）",
            "F002": "[{service_name}] 调度实例离线（实例名：{instance}）",
            "F003": "[{switch_name}] 交换机切换告警（涉及网段：{ip_segment}）",
            "F004": "[{host_name}] 宿主机无响应（IP：{host_ip}）",
            "F005": "[{service_name}] Pod状态异常（NotReady，当前副本数：{current}/{desired}）",
            "F006": "[{service_name}] SQL执行错误率超标（当前{value}%，阈值5%）"
        }

        # 生成告警（每个故障场景至少生成1个告警）
        for failure_code, info in self.failure_scenarios.items():
            # 只生成指定故障的告警（无指定则生成所有）
            if failure_info and failure_code != failure_code:
                continue

            if failure_code == "F003":
                # 交换机告警
                switch_ids = info.get("switch_ids", [])
                for switch_id in switch_ids:
                    switch = next((s for s in self.switches if s.get("switch_id") == switch_id), None)
                    if not switch:
                        continue

                    alerts.append({
                        "alert_id": f"ALERT-{uuid.uuid4().hex[:10].upper()}",
                        "alert_name": "交换机切换告警",
                        "switch_id": switch_id,
                        "switch_name": switch.get("switch_name", "未知交换机"),
                        "ip_segment": switch.get("ip_segment", "未知网段"),
                        "timestamp": (start_ts + timedelta(minutes=30)).isoformat(),
                        "severity": "CRITICAL",
                        "content": alert_templates[failure_code].format(
                            switch_name=switch.get("switch_name"),
                            ip_segment=switch.get("ip_segment")
                        ),
                        "impact_service_ids": info.get("impact_services", []),
                        "trace_id": self._generate_trace_id(),
                        "status": "UNRESOLVED",
                        "alert_source": "switch-monitor",
                        "threshold": "交换机主备切换触发"
                    })
            else:
                # 服务/主机告警
                target_ids = info.get("service_ids", []) + info.get("host_ids", [])
                for target_id in target_ids:
                    if target_id.startswith("S"):
                        # 服务告警
                        service = self._get_service_info(target_id)
                        service_id = service.get("service_id")
                        service_name = service.get("service_name")
                        ip = random.choice(service.get("ip_list", ["127.0.0.1"]))
                        host_id = random.choice(service.get("host_ids", ["UNKNOWN"]))
                        host_name = self._get_host_info(host_id).get("host_name", "未知主机")

                        # 生成动态值
                        if failure_code in ["F001", "F006"]:
                            value = round(random.uniform(60, 90), 2) if "率" in alert_templates[
                                failure_code] else round(random.uniform(600, 2000))
                        else:
                            value = ""

                        alerts.append({
                            "alert_id": f"ALERT-{uuid.uuid4().hex[:10].upper()}",
                            "alert_name": f"{service_name}故障告警",
                            "service_id": service_id,
                            "service_name": service_name,
                            "host_id": host_id,
                            "host_name": host_name,
                            "ip": ip,
                            "timestamp": (start_ts + timedelta(minutes=random.randint(30, 60))).isoformat(),
                            "severity": "CRITICAL" if service.get("critical_level") == "P0" else "WARNING",
                            "content": alert_templates[failure_code].format(
                                service_name=service_name,
                                value=value,
                                instance=random.choice(log_params["instances"]),
                                current=random.randint(1, 3),
                                desired=5
                            ),
                            "trace_id": self._generate_trace_id(),
                            "status": "UNRESOLVED",
                            "alert_source": "service-monitor",
                            "business_domain": service.get("business_domain", "未知"),
                            "threshold": "查询时延>500ms" if failure_code == "F001" else "错误率>5%" if failure_code == "F006" else "实例离线"
                        })
                    elif target_id.startswith("H"):
                        # 主机告警
                        host = self._get_host_info(target_id)
                        host_id = host.get("host_id")
                        host_name = host.get("host_name")
                        ip = host.get("ip", "127.0.0.1")
                        switch_id = host.get("switch_id", "UNKNOWN")

                        alerts.append({
                            "alert_id": f"ALERT-{uuid.uuid4().hex[:10].upper()}",
                            "alert_name": f"{host_name}故障告警",
                            "host_id": host_id,
                            "host_name": host_name,
                            "ip": ip,
                            "switch_id": switch_id,
                            "timestamp": (start_ts + timedelta(minutes=30)).isoformat(),
                            "severity": "CRITICAL",
                            "content": alert_templates[failure_code].format(
                                host_name=host_name,
                                host_ip=ip
                            ),
                            "trace_id": self._generate_trace_id(),
                            "status": "UNRESOLVED",
                            "alert_source": "host-monitor",
                            "impact_service_ids": info.get("impact_services", []),
                            "threshold": "主机ping不通持续30秒"
                        })

        # 落地为文件（确保所有文件都生成）
        data_files = {
            "url_metrics.json": url_metrics,
            "interface_metrics.json": interface_metrics,
            "service_logs.json": service_logs,
            "host_resources.json": host_resources,
            "trace_data.json": trace_data,
            "alerts.json": alerts
        }

        for filename, data in data_files.items():
            file_path = os.path.join(self.output_dir, filename)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"生成文件：{file_path}（数据条数：{len(data)}）")

        print(f"\n✅ 可观测数据生成完成！存储路径：{self.output_dir}")
        if failure_info:
            print(f"📌 模拟故障场景：{failure_info['name']}（影响服务：{','.join(failure_info['impact_services'])}）")
            print(
                f"📌 生成告警数：{len([a for a in alerts if any(s in a.get('impact_service_ids', []) for s in failure_info['impact_services'])])}")

    def generate_failure_plans(self) -> None:
        """生成证券金融场景故障预案知识库（完全匹配解析格式要求）"""
        failure_plans = [
            {
                "failure_code": "F001",
                "failure_type": "删除业务数据库的索引",
                "business_domain": "核心数据库",
                "critical_level": "P0",
                "failure_features": [
                    "数据库查询时延突增（>500ms）",
                    "接口成功率显著下降（%）",
                    "服务日志中出现慢查询报错",
                    "数据库主机CPU使用率持续>85%",
                    "关联trace_id存在大量查询操作失败"
                ],
                "impact_scope": {
                    "direct_impact": "核心数据库（S005）",
                    "indirect_impact": "交易核心（S001）、风控服务（S003）、清算服务（S004）",
                    "business_impact": "交易下单、撤单、查询功能异常，可能导致客户投诉和合规风险"
                },
                "compliance_risk": "高 - 违反《证券期货业信息系统安全管理办法》第23条（核心数据完整性要求），可能面临监管处罚",
                "emergency_plan": [
                    "1. 立即执行流量切分：将故障数据库实例的读流量切换至备库（需确认备库索引完整）",
                    "2. 暂停非核心业务写入：仅保留交易核心写入，减少数据库压力",
                    "3. 索引恢复操作：",
                    "   - 优先从索引备份文件恢复（路径：/backup/mysql/index/）",
                    "   - 无备份时，紧急创建缺失索引（执行SQL：CREATE INDEX idx_xxx ON table_name(column)）",
                    "   - 创建索引时使用LOW_PRIORITY，避免锁表影响交易",
                    "4. 性能验证：恢复后监控查询时延（目标ms）、成功率（目标>99.9%）",
                    "5. 流量回切：性能达标后，逐步将读流量切回主库",
                    "6. 合规审计：查询操作日志，定位索引删除责任人，完善权限管控（仅DBA组可操作索引）"
                ],
                "validation_metrics": ["查询时延", "接口成功率", "数据库CPU使用率", "慢查询数量"],
                "reference_doc": "《证券核心数据库运维手册V3.2》第4.3节",
                "stable_duration": "15分钟",
                "report_threshold": "30分钟",
                "rollback_step": "立即停止索引创建，切换至备库，恢复原始流量分配"
            },
            {
                "failure_code": "F002",
                "failure_type": "关闭某个调度实例",
                "business_domain": "清算服务",
                "critical_level": "P1",
                "failure_features": [
                    "定时清算任务未执行",
                    "清算数据延迟超过1小时",
                    "调度服务日志出现实例离线告警",
                    "交易核心（S001）清算结果查询失败"
                ],
                "impact_scope": {
                    "direct_impact": "清算服务（S004）",
                    "indirect_impact": "交易核心（S001）、客户资金对账",
                    "business_impact": "资金交割延迟，违反交易所清算时限要求"
                },
                "compliance_risk": "中 - 违反《证券登记结算管理办法》第56条（清算交收及时性要求），可能影响客户资金使用",
                "emergency_plan": [
                    "1. 重启离线调度实例：执行systemctl start scheduler-service，检查实例状态（systemctl status scheduler-service）",
                    "2. 手动触发未执行任务：通过运维平台执行daily_settle任务，指定日期参数",
                    "3. 数据校验：任务执行完成后，对比历史清算数据，确保无差异",
                    "4. 冗余配置：启动备用调度实例（scheduler-service-02），避免单点故障",
                    "5. 监控强化：添加调度实例状态告警，设置实例离线5分钟立即通知",
                    "6. 合规记录：提交《调度服务异常处置报告》至运维部和合规部"
                ],
                "validation_metrics": ["调度实例状态", "清算任务执行状态", "清算数据完整性", "对账成功率"],
                "reference_doc": "《证券清算系统运维规范V2.5》第7.2节",
                "stable_duration": "30分钟",
                "report_threshold": "1小时",
                "rollback_step": "停止手动触发的任务，恢复原始调度实例配置，重新执行清算流程"
            },
            {
                "failure_code": "F003",
                "failure_type": "交换机发生切换",
                "business_domain": "网络设备",
                "critical_level": "P0",
                "failure_features": [
                    "核心业务区网络时延>200ms",
                    "跨网段通信丢包率>5%",
                    "交换机日志出现主备切换记录",
                    "交易核心、行情服务接口超时率突增"
                ],
                "impact_scope": {
                    "direct_impact": "核心交换机（SW001）",
                    "indirect_impact": "交易核心（S001）、行情服务（S002）",
                    "business_impact": "实时交易、行情展示中断，影响客户交易体验"
                },
                "compliance_risk": "高 - 违反《证券期货业信息系统安全保障管理办法》第19条（系统可用性要求），可能引发群体性投诉",
                "emergency_plan": [
                    "1. 网络流量分流：将受影响业务流量切换至备用交换机（SW005）",
                    "2. 检查交换机状态：登录交换机管理界面，查看端口状态、链路带宽、日志信息",
                    "3. 恢复主交换机：若为配置错误，回滚至最近正确配置；若为硬件故障，联系厂商更换",
                    "4. 性能验证：监控网络时延（目标）、丢包率（目标）、端口使用率（目标<80%）",
                    "5. 流量回切：网络恢复正常后，逐步将流量切回主交换机",
                    "6. 冗余优化：增加交换机链路聚合，提升网络容错能力"
                ],
                "validation_metrics": ["网络时延", "丢包率", "端口使用率", "接口超时率"],
                "reference_doc": "《证券网络设备运维手册V4.1》第6.3节",
                "stable_duration": "10分钟",
                "report_threshold": "20分钟",
                "rollback_step": "立即停止流量分流，切换回原交换机配置，启用备用链路"
            },
            {
                "failure_code": "F004",
                "failure_type": "宿主机发生故障",
                "business_domain": "服务器设备",
                "critical_level": "P0",
                "failure_features": [
                    "宿主机ping无响应",
                    "虚拟机（VM）失联超过10分钟",
                    "主机监控系统显示CPU、内存无数据",
                    "部署在该主机的服务端口不可达"
                ],
                "impact_scope": {
                    "direct_impact": "交易服务主机（H001）",
                    "indirect_impact": "交易核心（S001）",
                    "business_impact": "交易服务节点下线，影响交易并发处理能力"
                },
                "compliance_risk": "高 - 违反《证券期货业信息系统安全保障管理办法》第21条（设备冗余要求），可能导致交易中断",
                "emergency_plan": [
                    "1. 重启宿主机：通过IPMI远程重启，若无效则安排机房人员现场重启",
                    "2. 虚拟机迁移：将故障主机上的VM迁移至备用主机（H010）",
                    "3. 服务恢复：启动迁移后的VM，检查服务状态（systemctl status trade-core）",
                    "4. 流量切分：将业务流量切换至正常运行的交易节点（H002）",
                    "5. 故障排查：查看主机日志（/var/log/messages），定位硬件或系统故障原因",
                    "6. 硬件维修：联系厂商更换故障硬件（如CPU、内存、硬盘）",
                    "7. 合规记录：记录故障处理过程，提交《生产主机故障处置报告》"
                ],
                "validation_metrics": ["主机可达性", "VM状态", "服务端口可用性", "接口成功率"],
                "reference_doc": "《证券服务器运维规范V3.3》第5.2节",
                "stable_duration": "20分钟",
                "report_threshold": "30分钟",
                "rollback_step": "停止VM迁移，将流量切回原主机（若已恢复），恢复原始服务部署架构"
            },
            {
                "failure_code": "F005",
                "failure_type": "K8s的pod部分状态不是ready",
                "business_domain": "交易核心",
                "critical_level": "P0",
                "failure_features": [
                    "Pod状态为NotReady，重启后无法恢复",
                    "服务副本数不足（当前80%）",
                    "接口请求失败率>30%",
                    "日志中出现连接池满、内存溢出报错",
                    "关联trace_id存在大量超时span"
                ],
                "impact_scope": {
                    "direct_impact": "交易核心服务（S001）",
                    "indirect_impact": "所有依赖交易核心的前端业务（如APP、Web交易终端）",
                    "business_impact": "交易请求处理能力下降，大量客户订单失败，引发投诉和舆情风险"
                },
                "compliance_risk": "高 - 违反《证券期货业信息系统安全保障管理办法》第25条（服务可用性要求），可能面临监管问询",
                "emergency_plan": [
                    "1. 查看Pod异常原因：执行kubectl describe pod  trade-namespace，定位故障（如资源不足、配置错误、健康检查失败）",
                    "2. 紧急扩容/重启：",
                    "   - 资源不足：执行kubectl scale deployment trade-core --replicas=8 -n trade-namespace，临时扩容",
                    "   - 配置错误：回滚至最近稳定版本（kubectl rollout undo deployment/trade-core -n trade-namespace）",
                    "   - 健康检查失败：重启异常Pod（kubectl delete pod -name> -n trade-namespace）",
                    "3. 连接池优化：临时调整数据库连接池参数（maxConnections=200），避免连接耗尽",
                    "4. 流量限制：通过Ingress限制非核心接口QPS，优先保障交易下单接口",
                    "5. 性能监控：实时监控Pod CPU、内存使用率，确保资源充足",
                    "6. 根因分析：故障恢复后，查看Pod日志（kubectl logs > -n trade-namespace），定位内存溢出、死锁等根本原因",
                    "7. 合规上报：向运维部、业务部提交《交易服务Pod异常处置报告》"
                ],
                "validation_metrics": ["Pod就绪状态", "接口失败率", "响应时间", "连接池使用率"],
                "reference_doc": "《证券K8s集群运维手册V3.0》第8.4节",
                "stable_duration": "15分钟",
                "report_threshold": "20分钟",
                "rollback_step": "停止扩容，回滚至原始副本数，恢复连接池默认参数，关闭流量限制"
            },
            {
                "failure_code": "F006",
                "failure_type": "数据库语句执行异常",
                "business_domain": "核心数据库",
                "critical_level": "P0",
                "failure_features": [
                    "SQL执行错误率>40%",
                    "日志中频繁出现语法错误、字段超长等报错",
                    "关联服务接口成功率骤降",
                    "数据库连接数突增（无效重试导致）"
                ],
                "impact_scope": {
                    "direct_impact": "核心数据库（S005）",
                    "indirect_impact": "交易核心（S001）、风控服务（S003）",
                    "business_impact": "交易下单、风控校验失败，影响交易正常进行"
                },
                "compliance_risk": "高 - 违反《证券期货业信息系统安全管理办法》第27条（数据处理准确性要求），可能导致数据不一致",
                "emergency_plan": [
                    "1. 拦截异常请求：在API网关层拦截触发错误的SQL请求（通过日志定位异常SQL特征）",
                    "2. 关闭无效重试：通知开发团队临时关闭服务端的数据库重试机制，避免连接耗尽",
                    "3. 修复异常SQL：",
                    "   - 定位异常SQL：通过数据库慢查询日志、应用日志提取错误SQL",
                    "   - 语法错误：修正SQL语法后重新发布服务",
                    "   - 字段超长：调整表字段长度（ALTER TABLE table_name MODIFY COLUMN column_name VARCHAR(255)）",
                    "   - 类型不匹配：统一应用与数据库字段数据类型",
                    "4. 数据库保护：临时调整数据库最大连接数（set global max_connections=1000），避免连接占满",
                    "5. 验证恢复：监控SQL错误率（目标<0.1%）、接口成功率（目标>99.9%）",
                    "6. 规范管控：完善SQL审核机制，上线前强制进行语法、性能校验",
                    "7. 合规记录：记录异常SQL来源、影响范围，提交《数据库SQL异常处置报告》"
                ],
                "validation_metrics": ["SQL错误率", "接口成功率", "数据库连接数", "异常日志数量"],
                "reference_doc": "《证券核心数据库运维手册V3.2》第6.1节",
                "stable_duration": "10分钟",
                "report_threshold": "15分钟",
                "rollback_step": "停止SQL修复操作，回滚表结构变更，恢复数据库连接数默认配置"
            }
        ]

        # 落地故障预案知识库
        plan_path = os.path.join(self.output_dir, "failure_plans.json")
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(failure_plans, f, ensure_ascii=False, indent=2)
        print(f"生成故障预案知识库：{plan_path}（预案数量：{len(failure_plans)}）")

    def generate_failure_plans_2(self) -> None:
        """生成证券金融场景故障预案知识库（完整版）"""
        failure_plans = [
            {
                "failure_code": "F001",
                "failure_type": "删除业务数据库的索引",
                "business_domain": "核心数据库",
                "critical_level": "P0",
                "failure_features": [
                    "数据库查询时延突增（>500ms）",
                    "接口成功率显著下降（%）",
                    "服务日志中出现慢查询报错",
                    "数据库主机CPU使用率持续>85%",
                    "关联trace_id存在大量查询操作失败"
                ],
                "impact_scope": {
                    "direct_impact": "核心数据库（S005）",
                    "indirect_impact": "交易核心（S001）、风控服务（S003）、清算服务（S004）",
                    "business_impact": "交易下单、撤单、查询功能异常，可能导致客户投诉和合规风险"
                },
                "emergency_plan": [
                    "1. 立即执行流量切分：将故障数据库实例的读流量切换至备库（需确认备库索引完整）",
                    "2. 暂停非核心业务写入：仅保留交易核心写入，减少数据库压力",
                    "3. 索引恢复操作：",
                    "   - 优先从索引备份文件恢复（路径：/backup/mysql/index/）",
                    "   - 无备份时，紧急创建缺失索引（执行SQL：CREATE INDEX idx_xxx ON table_name(column)）",
                    "   - 创建索引时使用LOW_PRIORITY，避免锁表影响交易",
                    "4. 性能验证：恢复后监控查询时延（目标<200ms）、成功率（目标>99.9%）",
                    "5. 流量回切：性能达标后，逐步将读流量切回主库",
                    "6. 合规审计：查询操作日志，定位索引删除责任人，完善权限管控（仅DBA组可操作索引）"
                ],
                "validation_metrics": ["查询时延", "接口成功率", "数据库CPU使用率", "慢查询数量"],
                "reference_doc": "《证券核心数据库运维手册V3.2》第4.3节"
            },
            {
                "failure_code": "F002",
                "failure_type": "关闭某个调度实例",
                "business_domain": "清算服务",
                "critical_level": "P1",
                "failure_features": [
                    "定时清算任务未执行",
                    "清算数据延迟超过1小时",
                    "调度服务日志出现实例离线告警",
                    "交易核心（S001）清算结果查询失败"
                ],
                "impact_scope": {
                    "direct_impact": "清算服务（S004）",
                    "indirect_impact": "交易核心（S001）、客户资金对账",
                    "business_impact": "资金交割延迟，违反交易所清算时限要求"
                },
                "emergency_plan": [
                    "1. 重启离线调度实例：执行systemctl start scheduler-service，检查实例状态（systemctl status scheduler-service）",
                    "2. 手动触发未执行任务：通过运维平台执行daily_settle任务，指定日期参数",
                    "3. 数据校验：任务执行完成后，对比历史清算数据，确保无差异",
                    "4. 冗余配置：启动备用调度实例（scheduler-service-02），避免单点故障",
                    "5. 监控强化：添加调度实例状态告警，设置实例离线5分钟立即通知",
                    "6. 合规记录：提交《调度服务异常处置报告》至运维部和合规部"
                ],
                "validation_metrics": ["调度实例状态", "清算任务执行状态", "清算数据完整性", "对账成功率"],
                "reference_doc": "《证券清算系统运维规范V2.5》第7.2节"
            },
            {
                "failure_code": "F003",
                "failure_type": "交换机发生切换",
                "business_domain": "网络设备",
                "critical_level": "P0",
                "failure_features": [
                    "核心业务区网络时延>200ms",
                    "跨网段通信丢包率>5%",
                    "交换机日志出现主备切换记录",
                    "交易核心、行情服务接口超时率突增"
                ],
                "impact_scope": {
                    "direct_impact": "核心交换机（SW001）",
                    "indirect_impact": "交易核心（S001）、行情服务（S002）",
                    "business_impact": "实时交易、行情展示中断，影响客户交易体验"
                },
                "emergency_plan": [
                    "1. 网络流量分流：将受影响业务流量切换至备用交换机（SW005）",
                    "2. 检查交换机状态：登录交换机管理界面，查看端口状态、链路带宽、日志信息",
                    "3. 恢复主交换机：若为配置错误，回滚至最近正确配置；若为硬件故障，联系厂商更换",
                    "4. 性能验证：监控网络时延（目标<50ms）、丢包率（目标.1%）、端口使用率（目标%）",
                    "5. 流量回切：网络恢复正常后，逐步将流量切回主交换机",
                    "6. 冗余优化：增加交换机链路聚合，提升网络容错能力"
                ],
                "validation_metrics": ["网络时延", "丢包率", "端口使用率", "接口超时率"],
                "reference_doc": "《证券网络设备运维手册V4.1》第6.3节"
            },
            {
                "failure_code": "F004",
                "failure_type": "宿主机发生故障",
                "business_domain": "服务器设备",
                "critical_level": "P0",
                "failure_features": [
                    "宿主机ping无响应",
                    "虚拟机（VM）失联超过10分钟",
                    "主机监控系统显示CPU、内存无数据",
                    "部署在该主机的服务端口不可达"
                ],
                "impact_scope": {
                    "direct_impact": "交易服务主机（H001）",
                    "indirect_impact": "交易核心（S001）",
                    "business_impact": "交易服务节点下线，影响交易并发处理能力"
                },
                "emergency_plan": [
                    "1. 重启宿主机：通过IPMI远程重启，若无效则安排机房人员现场重启",
                    "2. 虚拟机迁移：将故障主机上的VM迁移至备用主机（H010）",
                    "3. 服务恢复：启动迁移后的VM，检查服务状态（systemctl status trade-core）",
                    "4. 流量切分：将业务流量切换至正常运行的交易节点（H002）",
                    "5. 故障排查：查看主机日志（/var/log/messages），定位硬件或系统故障原因",
                    "6. 硬件维修：联系厂商更换故障硬件（如CPU、内存、硬盘）",
                    "7. 合规记录：记录故障处理过程，提交《生产主机故障处置报告》"
                ],
                "validation_metrics": ["主机可达性", "VM状态", "服务端口可用性", "接口成功率"],
                "reference_doc": "《证券服务器运维规范V3.3》第5.2节"
            },
            {
                "failure_code": "F005",
                "failure_type": "K8s的pod部分状态不是ready",
                "business_domain": "交易核心",
                "critical_level": "P0",
                "failure_features": [
                    "Pod状态为NotReady，重启后无法恢复",
                    "服务副本数不足（当前0%）",
                    "接口请求失败率>30%",
                    "日志中出现连接池满、内存溢出报错",
                    "关联trace_id存在大量超时span"
                ],
                "impact_scope": {
                    "direct_impact": "交易核心服务（S001）",
                    "indirect_impact": "所有依赖交易核心的前端业务（如APP、Web交易终端）",
                    "business_impact": "交易请求处理能力下降，大量客户订单失败，引发投诉和舆情风险"
                },
                "emergency_plan": [
                    "1. 查看Pod异常原因：执行kubectl describe pod <pod-name> -n trade-namespace，定位故障（如资源不足、配置错误、健康检查失败）",
                    "2. 紧急扩容/重启：",
                    "   - 资源不足：执行kubectl scale deployment trade-core --replicas=8 -n trade-namespace，临时扩容",
                    "   - 配置错误：回滚至最近稳定版本（kubectl rollout undo deployment/trade-core -n trade-namespace）",
                    "   - 健康检查失败：重启异常Pod（kubectl delete pod > -n trade-namespace）",
                    "3. 连接池优化：临时调整数据库连接池参数（maxConnections=200），避免连接耗尽",
                    "4. 流量限制：通过Ingress限制非核心接口QPS，优先保障交易下单接口",
                    "5. 性能监控：实时监控Pod CPU、内存使用率，确保资源充足",
                    "6. 根因分析：故障恢复后，查看Pod日志（kubectl logs  -n trade-namespace），定位内存溢出、死锁等根本原因",
                    "7. 合规上报：向运维部、业务部提交《交易服务Pod异常处置报告》"
                ],
                "validation_metrics": ["Pod就绪状态", "接口失败率", "响应时间", "连接池使用率"],
                "reference_doc": "《证券K8s集群运维手册V3.0》第8.4节"
            },
            {
                "failure_code": "F006",
                "failure_type": "数据库语句执行异常",
                "business_domain": "核心数据库",
                "critical_level": "P0",
                "failure_features": [
                    "SQL执行错误率>40%",
                    "日志中频繁出现语法错误、字段超长等报错",
                    "关联服务接口成功率骤降",
                    "数据库连接数突增（无效重试导致）"
                ],
                "impact_scope": {
                    "direct_impact": "核心数据库（S005）",
                    "indirect_impact": "交易核心（S001）、风控服务（S003）",
                    "business_impact": "交易下单、风控校验失败，影响交易正常进行"
                },
                "emergency_plan": [
                    "1. 拦截异常请求：在API网关层拦截触发错误的SQL请求（通过日志定位异常SQL特征）",
                    "2. 关闭无效重试：通知开发团队临时关闭服务端的数据库重试机制，避免连接耗尽",
                    "3. 修复异常SQL：",
                    "   - 定位异常SQL：通过数据库慢查询日志、应用日志提取错误SQL",
                    "   - 语法错误：修正SQL语法后重新发布服务",
                    "   - 字段超长：调整表字段长度（ALTER TABLE table_name MODIFY COLUMN column_name VARCHAR(255)）",
                    "   - 类型不匹配：统一应用与数据库字段数据类型",
                    "4. 数据库保护：临时调整数据库最大连接数（set global max_connections=1000），避免连接占满",
                    "5. 验证恢复：监控SQL错误率（目标<0.1%）、接口成功率（目标>99.9%）",
                    "6. 规范管控：完善SQL审核机制，上线前强制进行语法、性能校验",
                    "7. 合规记录：记录异常SQL来源、影响范围，提交《数据库SQL异常处置报告》"
                ],
                "validation_metrics": ["SQL错误率", "接口成功率", "数据库连接数", "异常日志数量"],
                "reference_doc": "《证券核心数据库运维手册V3.2》第6.1节"
            }
        ]

        # 落地故障预案知识库
        plan_path = os.path.join(self.output_dir, "failure_plans.json")
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(failure_plans, f, ensure_ascii=False, indent=2)
        print(f"生成故障预案知识库：{plan_path}（预案数量：{len(failure_plans)}）")

def main():
    """脚本入口（支持无参数运行/指定故障场景运行）"""
    import argparse
    parser = argparse.ArgumentParser(description="证券金融场景可观测数据生成器")
    parser.add_argument(
        "-f", "--failure",
        type=str,
        choices=["F001", "F002", "F003", "F004", "F005", "F006"],
        help="指定模拟的故障场景（可选：F001-F006），不指定则生成正常数据"
    )
    parser.add_argument(
        "-p", "--plans",
        action="store_true",
        help="仅生成故障预案知识库（不生成观测数据）"
    )
    args = parser.parse_args()

    generator = SecFinanceDataGenerator()

    if args.plans:
        # 仅生成故障预案
        generator.generate_failure_plans()
        print("\n✅ 故障预案知识库生成完成！")
    else:
        # 生成可观测数据（含可选故障场景）
        generator.generate_observability_data(failure_code=args.failure)
        # 同时生成故障预案
        generator.generate_failure_plans()
        print("\n✅ 所有数据生成完成！包含：可观测数据 + 故障预案知识库")

if __name__ == "__main__":
    main()