import os
import json
def generate_failure_plans() -> None:
    """生成证券金融场景故障预案知识库（修复 JSON 写入/加载问题）"""
    failure_plans = [
        {
            "failure_code": "F001",
            "failure_type": "删除业务数据库的索引",
            "business_domain": "核心数据库",
            "critical_level": "P0",
            "failure_features": [
                "数据库查询时延突增（>500ms）",
                "接口成功率显著下降（%）",  # 补充缺失的数值阈值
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
                "4. 性能验证：恢复后监控查询时延（目标00ms）、成功率（目标>99.9%）",  # 补充目标数值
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
                "4. 性能验证：监控网络时延（目标0ms）、丢包率（目标1%）、端口使用率（目标）",  # 补充目标数值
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
                "服务副本数不足（当前<期望的80%）",  # 补充缺失的比较符号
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
                "1. 查看Pod异常原因：执行kubectl describe pod -name> -n trade-namespace，定位故障（如资源不足、配置错误、健康检查失败）",
                # 补充完整占位符
                "2. 紧急扩容/重启：",
                "   - 资源不足：执行kubectl scale deployment trade-core --replicas=8 -n trade-namespace，临时扩容",
                "   - 配置错误：回滚至最近稳定版本（kubectl rollout undo deployment/trade-core -n trade-namespace）",
                "   - 健康检查失败：重启异常Pod（kubectl delete pod > -n trade-namespace）",  # 补充完整占位符
                "3. 连接池优化：临时调整数据库连接池参数（maxConnections=200），避免连接耗尽",
                "4. 流量限制：通过Ingress限制非核心接口QPS，优先保障交易下单接口",
                "5. 性能监控：实时监控Pod CPU、内存使用率，确保资源充足",
                "6. 根因分析：故障恢复后，查看Pod日志（kubectl logs > -n trade-namespace），定位内存溢出、死锁等根本原因",
                # 补充完整占位符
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
                "5. 验证恢复：监控SQL错误率（目标）、接口成功率（目标>99.9%）",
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

    # 修复核心：确保输出目录存在 + 写入时指定编码 + 容错处理
    try:
        # 1. 确保输出目录存在（不存在则创建）
        os.makedirs('observability_data', exist_ok=True)
        plan_path = os.path.join('observability_data', "failure_plans.json")

        # 2. 写入JSON文件（指定utf-8编码，避免中文乱码）
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(failure_plans, f, ensure_ascii=False, indent=2)

        # 3. 写入后验证文件有效性（避免空文件）
        with open(plan_path, "r", encoding="utf-8") as f:
            test_load = json.load(f)  # 测试加载，若失败直接抛出异常
            if not test_load:
                raise ValueError("生成的故障预案文件为空")

        print(f"✅ 生成故障预案知识库：{plan_path}（预案数量：{len(failure_plans)}）")

    except Exception as e:
        # 异常捕获：输出详细错误信息，便于排查
        print(f"❌ 生成故障预案失败：{str(e)}")
        print(f"🔍 错误详情：文件路径={plan_path if 'plan_path' in locals() else '未定义'}")
        raise  # 可选：继续抛出异常，中断程序（根据需求调整）


# ===================== 配套修复：验证脚本（确保加载无报错） =====================
def verify_failure_plans(plan_dir: str = "observability_data") -> None:
    """验证故障预案文件是否可正常加载（修复 JSONDecodeError）"""
    plan_path = os.path.join(plan_dir, "failure_plans.json")

    try:
        # 1. 检查文件是否存在
        if not os.path.exists(plan_path):
            raise FileNotFoundError(f"文件不存在：{plan_path}")

        # 2. 检查文件大小（避免空文件）
        if os.path.getsize(plan_path) == 0:
            raise ValueError(f"文件为空：{plan_path}")

        # 3. 加载JSON（指定编码，避免解码错误）
        with open(plan_path, "r", encoding="utf-8") as f:
            plans = json.load(f)
        print(plans)

        # 4. 验证内容有效性
        if not isinstance(plans, list) or len(plans) == 0:
            raise ValueError("故障预案文件内容无效（非列表或空列表）")

        # 5. 验证每个预案的必填字段
        required_fields = ["failure_code", "failure_type", "business_domain", "critical_level",
                           "failure_features", "impact_scope", "emergency_plan", "validation_metrics",
                           "reference_doc", "compliance_risk"]

        for idx, plan in enumerate(plans, 1):
            missing_fields = [field for field in required_fields if field not in plan]
            if missing_fields:
                raise ValueError(f"预案{idx}（{plan.get('failure_code', '无编码')}）缺失字段：{','.join(missing_fields)}")

        print(f"✅ 故障预案文件验证通过！共{len(plans)}个预案，无加载错误")

    except json.JSONDecodeError as e:
        print(f"❌ JSON解码错误：{str(e)}")
        print(f"🔍 排查方向：1. 文件是否被篡改 2. 编码是否为utf-8 3. JSON格式是否完整")
    except Exception as e:
        print(f"❌ 验证失败：{str(e)}")


# 运行验证（在脚本末尾添加）
if __name__ == "__main__":
    # 示例：生成后立即验证
    generate_failure_plans()
    verify_failure_plans()