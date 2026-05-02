import json
from datetime import datetime
from typing import Dict, List, Any

# ==================== 1. 证券行业IT服务层次模型（自顶向下） ====================
# 业务层（投资者终端/柜台系统）→ 应用层（行情服务/交易服务/清算服务）→ 平台层（K8s集群/调度中心）→ 基础设施层（主机/交换机/存储）
# 故障分析：自顶向下（从交易失败现象追溯到基础设施问题）；故障影响：自底向上（交换机故障→交易服务中断→投资者无法下单）

# ==================== 2. 可观测数据（证券核心业务场景） ====================
observability_data = {
    # 1.1 关键URL（证券核心业务入口）
    "key_urls": [
        {"url": "https://trade.xxxsec.com/api/entrust", "status": "503", "response_time": 2500, "desc": "委托交易接口（投资者下单核心入口）"},
        {"url": "https://market.xxxsec.com/api/quote", "status": "200", "response_time": 150, "desc": "实时行情推送接口"},
        {"url": "https://clear.xxxsec.com/api/settle", "status": "200", "response_time": 300, "desc": "清算交收接口"}
    ],
    # 1.2 接口黄金指标（交易时段5分钟粒度，证券行业对成功率要求≥99.99%）
    "api_metrics": [
        {"api": "/api/entrust", "request_count": 8500, "success_rate": 0.28, "latency_p95": 2200, "timestamp": "2025-06-10 09:35:00", "desc": "开盘后委托高峰，成功率骤降"},
        {"api": "/api/quote", "request_count": 50000, "success_rate": 0.9998, "latency_p95": 180, "timestamp": "2025-06-10 09:35:00", "desc": "行情接口运行正常"},
        {"api": "/api/settle", "request_count": 1200, "success_rate": 0.999, "latency_p95": 350, "timestamp": "2025-06-10 09:35:00", "desc": "清算接口运行正常"}
    ],
    # 1.3 服务日志（交易核心服务Pod日志，证券系统日志需留存≥6个月）
    "service_logs": [
        {"pod_name": "trade-service-6f87d5c4b8-9xw2z", "log_level": "ERROR", "content": "Database connection pool exhausted, max connections 200 reached", "timestamp": "2025-06-10 09:32:15", "thread": "pool-2-thread-10", "desc": "交易服务连接行情数据库超时"},
        {"pod_name": "trade-service-6f87d5c4b8-9xw2z", "log_level": "WARN", "content": "Slow SQL: SELECT * FROM entrust_order WHERE client_id = ? AND trade_date = '20250610' (cost 3800ms)", "timestamp": "2025-06-10 09:30:45", "thread": "pool-2-thread-5", "desc": "委托订单查询SQL无索引，全表扫描"},
        {"pod_name": "schedule-service-7c98f4d2a1-3y5t7", "log_level": "ERROR", "content": "Scheduler instance [instance-02] is offline, task [order_sync] stopped", "timestamp": "2025-06-10 09:25:00", "thread": "main", "desc": "订单同步调度实例宕机"}
    ],
    # 1.4 主机基础资源指标（证券核心交易区主机，要求CPU使用率≤70%）
    "host_metrics": [
        {"host_ip": "172.16.10.201", "host_name": "trade-host-01", "cpu_usage": 88, "mem_usage": 82, "disk_io_read": 1200, "disk_io_write": 800, "timestamp": "2025-06-10 09:35:00", "desc": "交易服务宿主机CPU飙升"},
        {"host_ip": "172.16.10.202", "host_name": "market-host-01", "cpu_usage": 45, "mem_usage": 55, "disk_io_read": 3000, "disk_io_write": 500, "timestamp": "2025-06-10 09:35:00", "desc": "行情服务宿主机资源正常"},
        {"host_ip": "172.16.20.101", "host_name": "db-host-01", "cpu_usage": 92, "mem_usage": 78, "disk_io_read": 5000, "disk_io_write": 2000, "timestamp": "2025-06-10 09:35:00", "desc": "行情数据库主机CPU耗尽"}
    ],
    # 1.5 服务调用链数据（证券交易链路：客户端→网关→交易服务→行情数据库→清算服务）
    "trace_data": [
        {"trace_id": "trace-sec-20250610-12345", "span_id": "span-67890", "service": "trade-service", "child_service": "quote-db", "duration": 3500, "status": "ERROR", "error_msg": "connection timeout", "desc": "交易服务调用行情数据库超时"},
        {"trace_id": "trace-sec-20250610-12346", "span_id": "span-67891", "service": "gateway-service", "child_service": "trade-service", "duration": 2800, "status": "ERROR", "error_msg": "upstream service unavailable", "desc": "网关调用交易服务失败"}
    ],
    # 1.6 告警数据（证券行业告警分级：P0-核心交易中断，P1-行情延迟，P2-非核心功能异常）
    "alerts": [
        {"alert_id": "alert-sec-p0-001", "alert_name": "PodNotReady", "resource": "trade-service-6f87d5c4b8-9xw2z", "severity": "P0", "timestamp": "2025-06-10 09:33:00", "desc": "交易服务Pod异常，影响投资者下单"},
        {"alert_id": "alert-sec-p0-002", "alert_name": "ApiSuccessRateDrop", "resource": "/api/entrust", "severity": "P0", "timestamp": "2025-06-10 09:35:00", "desc": "委托接口成功率低于30%，触发熔断"},
        {"alert_id": "alert-sec-p1-001", "alert_name": "DbCpuHigh", "resource": "quote-db", "severity": "P1", "timestamp": "2025-06-10 09:28:00", "desc": "行情数据库CPU使用率超过90%"}
    ]
}

# ==================== 3. 关联数据（证券IT系统CMDB拓扑关系） ====================
relation_data = {
    # 3.1 CMDB组件集群主机关系（证券核心系统集群划分：交易集群/行情集群/清算集群）
    "cmdb": [
        {
            "service": "trade-service",
            "cluster": "trade-cluster",
            "namespace": "sec-trade",
            "pods": ["trade-service-6f87d5c4b8-9xw2z", "trade-service-6f87d5c4b8-7y3x1"],
            "hosts": ["172.16.10.201", "172.16.10.202"],
            "db_instance": "quote-db-master",
            "desc": "委托交易核心服务，双Pod部署"
        },
        {
            "service": "schedule-service",
            "cluster": "schedule-cluster",
            "namespace": "sec-schedule",
            "pods": ["schedule-service-7c98f4d2a1-3y5t7", "schedule-service-7c98f4d2a1-8x6w2"],
            "hosts": ["172.16.10.203", "172.16.10.204"],
            "desc": "订单同步/清算调度服务，主备模式"
        }
    ],
    # 3.2 IP网段和交换机关系（证券网络分区：交易区/行情区/办公区，物理隔离）
    "ip_switch": [
        {"network_segment": "172.16.10.0/24", "switch": "switch-trade-001", "port": "GigabitEthernet0/2", "zone": "trade-zone", "desc": "核心交易区交换机，双机热备"},
        {"network_segment": "172.16.20.0/24", "switch": "switch-db-001", "port": "GigabitEthernet0/3", "zone": "db-zone", "desc": "数据库区交换机"},
        {"network_segment": "192.168.10.0/24", "switch": "switch-office-001", "port": "GigabitEthernet0/1", "zone": "office-zone", "desc": "办公区交换机"}
    ],
    # 3.3 虚拟机和宿主机关系（证券核心系统虚拟机部署在物理机上，禁止超分）
    "vm_host": [
        {"vm_ip": "172.16.10.201", "vm_name": "vm-trade-01", "host_ip": "10.0.0.101", "host_name": "phy-host-01", "cpu_allocation": "8核", "mem_allocation": "16G"},
        {"vm_ip": "172.16.20.101", "vm_name": "vm-db-01", "host_ip": "10.0.0.201", "host_name": "phy-db-host-01", "cpu_allocation": "16核", "mem_allocation": "64G"}
    ],
    # 3.4 服务拓扑关系（证券交易核心链路：客户端→网关→交易服务→行情DB→清算服务）
    "service_topology": [
        "client → gateway-service → trade-service → quote-db",
        "trade-service → clear-service → settle-db",
        "market-service → quote-db → client"
    ],
    # 3.5 IP端口访问关系（证券系统严格端口管控，仅开放必要端口）
    "ip_port": [
        {"pod_ip": "172.16.10.201", "port": 8080, "target_service": "trade-service", "allow_source": "172.16.10.0/24", "desc": "交易服务内部通信端口"},
        {"pod_ip": "172.16.20.101", "port": 3306, "target_service": "quote-db", "allow_source": "172.16.10.0/24", "desc": "行情数据库端口，仅允许交易服务访问"},
        {"pod_ip": "192.168.10.101", "port": 80, "target_service": "web-service", "allow_source": "0.0.0.0/0", "desc": "官网Web端口"}
    ]
}

# ==================== 4. 证券行业典型故障案例库（RAG知识库） ====================
fault_cases = [
    {
        "fault_id": "case-sec-p0-001",
        "fault_phenomenon": "K8s pod部分状态不是ready（trade-service Pod异常）",
        "root_cause": "开盘后委托交易高峰，业务大查询（无索引的订单查询SQL）导致行情数据库连接池耗尽（max_connections=200），交易服务无法建立新连接，触发Pod健康检查失败；同时数据库主机CPU使用率飙升至92%，加剧连接超时",
        "observability_signs": "委托接口成功率降至28%，P95时延2200ms；trade-service Pod日志报connection pool exhausted；调用链显示trade-service→quote-db超时；db-host-01 CPU使用率92%",
        "solution": [
            "1. 临时应急（SRE 5分钟内执行）：① 重启异常trade-service Pod释放连接（kubectl restart pod trade-service-6f87d5c4b8-9xw2z -n sec-trade）；② 临时提升quote-db连接池参数（max_connections从200调整为500）；③ 对慢查询SQL执行kill操作，终止全表扫描请求",
            "2. 短期优化（开发+SRE 24小时内完成）：① 为entrust_order表的client_id+trade_date字段添加联合索引；② 配置trade-service Pod的资源限制（CPU从4核提升至8核，内存从8G提升至16G）；③ 开启数据库读写分离，将查询请求路由至从库",
            "3. 长期规划（架构组 1个月内完成）：① 引入分布式缓存（Redis）缓存热门订单数据，减轻数据库压力；② 实现交易服务的水平扩容，根据委托量自动扩缩容；③ 建立慢查询监控告警，提前识别SQL风险"
        ],
        "impact_scope": "个人投资者委托下单失败，机构客户API下单失败，影响开盘后交易高峰；行情推送服务正常，不影响投资者查看行情",
        "sec_industry_requirement": "符合证券行业《证券期货业信息系统安全保障管理办法》，核心交易系统故障恢复时间≤15分钟"
    },
    {
        "fault_id": "case-sec-p0-002",
        "fault_phenomenon": "删除业务数据库的索引（quote-db的stock_code索引被误删）",
        "root_cause": "运维人员误操作删除quote-db中stock_info表的stock_code索引，导致行情查询SQL全表扫描，数据库CPU使用率飙升至95%，交易服务查询行情数据超时",
        "observability_signs": "quote-db主机CPU使用率95%，磁盘IO读写飙升；行情接口时延从150ms升至2000ms；交易服务日志报SQL timeout；委托接口成功率降至40%",
        "solution": [
            "1. 紧急恢复（DBA 10分钟内执行）：① 从备份中恢复stock_code索引（CREATE INDEX idx_stock_code ON stock_info(stock_code)）；② 暂停非核心行情查询请求，优先保障交易服务查询；③ 切换行情查询至从库，主库专注交易写入",
            "2. 整改措施（运维+DBA 7天内完成）：① 建立数据库索引变更审批流程，禁止直接在生产库执行DROP INDEX操作；② 定期备份数据库索引结构，每日校验；③ 对生产库的DML操作进行审计，记录操作人、操作时间和SQL语句"
        ],
        "impact_scope": "行情推送延迟，交易服务下单时行情数据获取超时，投资者无法实时看到股票价格，委托下单失败",
        "sec_industry_requirement": "符合《证券期货业数据安全管理指引》，数据库操作需留痕，变更需审批"
    },
    {
        "fault_id": "case-sec-p0-003",
        "fault_phenomenon": "宿主机发生故障（phy-host-01硬件故障）",
        "root_cause": "核心交易宿主机phy-host-01硬盘损坏，导致其上的vm-trade-01虚拟机宕机，trade-service Pod部署在该虚拟机上，Pod全部NotReady，交易服务中断",
        "observability_signs": "phy-host-01监控失联，vm-trade-01状态down；trade-service Pod全部NotReady；委托接口返回503；告警系统触发P0级告警",
        "solution": [
            "1. 应急迁移（SRE 15分钟内执行）：① 将vm-trade-01从故障宿主机迁移至备用宿主机phy-host-02；② 重启trade-service集群，确保双Pod正常运行；③ 切换交易流量至备用Pod，恢复委托功能",
            "2. 长期保障（运维 30天内完成）：① 对核心交易宿主机进行硬件巡检，更换老化硬盘；② 实现核心服务Pod的跨宿主机部署，避免单点故障；③ 配置宿主机故障自动迁移策略，RTO≤15分钟"
        ],
        "impact_scope": "核心交易服务中断，所有投资者无法下单，行情服务正常",
        "sec_industry_requirement": "符合《证券期货业灾难恢复管理指引》，核心系统RTO≤15分钟，RPO≤5分钟"
    },
    {
        "fault_id": "case-sec-p1-001",
        "fault_phenomenon": "关闭某个调度实例（schedule-service instance-02宕机）",
        "root_cause": "订单同步调度实例instance-02因内存溢出宕机，主备切换失败，导致订单数据无法同步至清算系统，影响后续清算交收",
        "observability_signs": "schedule-service日志报OutOfMemoryError；订单同步任务状态为stopped；清算系统订单数据滞后；告警系统触发P1级告警",
        "solution": [
            "1. 应急恢复（运维 30分钟内执行）：① 重启宕机的调度实例instance-02；② 手动触发订单同步任务，补全滞后数据；③ 检查主备切换配置，修复切换失败问题",
            "2. 优化措施（开发 7天内完成）：① 优化调度任务内存使用，避免内存溢出；② 完善主备切换监控，当主实例异常时自动切换；③ 增加调度任务的重试机制，确保数据一致性"
        ],
        "impact_scope": "订单数据同步延迟，清算交收时间延长，不影响实时交易",
        "sec_industry_requirement": "符合《证券期货业数据治理指引》，数据同步时延≤5分钟"
    }
]

# ==================== 5. 保存模拟数据到文件 ====================
with open("sec_observability_data.json", "w", encoding="utf-8") as f:
    json.dump(observability_data, f, indent=2, ensure_ascii=False)

with open("sec_relation_data.json", "w", encoding="utf-8") as f:
    json.dump(relation_data, f, indent=2, ensure_ascii=False)

with open("sec_fault_cases.json", "w", encoding="utf-8") as f:
    json.dump(fault_cases, f, indent=2, ensure_ascii=False)

print("✅ 证券行业模拟数据生成完成，生成文件：")
print("1. sec_observability_data.json - 可观测数据（URL/指标/日志/调用链/告警）")
print("2. sec_relation_data.json - 关联数据（CMDB/网络/拓扑）")
print("3. sec_fault_cases.json - 故障案例库（RAG知识库）")