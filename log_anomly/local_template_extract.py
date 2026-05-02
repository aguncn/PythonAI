import re
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from collections import defaultdict


# -------------------------- Drain3 配置（适配金融日志） --------------------------
def init_drain3_config():
    """初始化 Drain3 配置，优化金融日志模板提取效果"""
    config = TemplateMinerConfig()

    # 1. 核心参数（针对金融日志格式优化）
    # config.drain. = 4  # 前缀长度（金融日志字段固定，前缀设为4更精准）
    config.drain.sim_th = 0.9  # 相似度阈值（≥0.9视为同一模板，降低误判）
    config.drain.max_children = 10  # 每个节点最大子节点数（适配12个模板的规模）
    config.drain.max_depth = 5  # 树最大深度（匹配金融日志字段层级）

    # 2. 金融专属变量正则（Drain3 自动识别并替换为 <*>）
    config.masking = True  # 启用变量掩码
    config.mask_prefix = "<"
    config.mask_suffix = ">"
    # 自定义变量正则（覆盖默认规则，适配金融场景）
    config.custom_masking_regex = [
        r"T\d{17}",  # TRANS_ID：T+17位数字
        r"62[0-9]{14,17}",  # USER_ID：银行卡号
        r"\d+\.\d{2}",  # AMOUNT：金额（保留2位小数）
        r"\d{4}-\d{2}-\d{2}",  # DATE：日期
        r"\d{2}:\d{2}:\d{2}",  # TIME：时间
        r"[京津沪渝粤苏浙鲁川陕豫]{2}[^|]+",  # BRANCH：分行名称
        r"手机银行|网上银行|ATM|柜台",  # CHANNEL：交易渠道
    ]

    # 3. 分隔符配置（匹配金融日志的 | 和 : 分隔）
    config.drain.delimiters = ["|", ": ", " "]

    return config


# -------------------------- 核心流程 --------------------------
def extract_templates_with_drain3():
    # 1. 初始化 Drain3
    config = init_drain3_config()
    template_miner = TemplateMiner(config=config)
    print("Drain3 模板提取器初始化完成（金融日志优化配置）")

    # 2. 加载预处理后的日志（复用原有预处理结果，无需重复处理）
    preprocessed_logs = pd.read_csv("local_preprocessed_logs.csv")["processed_log"].tolist()
    print(f"加载预处理日志：{len(preprocessed_logs)}条")

    # 3. 批量提取模板（Drain3 自动聚类）
    template_count = defaultdict(int)  # 统计每个模板的日志数量
    log_template_map = []  # 日志-模板映射关系
    for log in preprocessed_logs:
        # 移除日志中的脱敏标记（避免影响模板提取）
        clean_log = log.replace("XXXX", "")
        # Drain3 提取模板
        result = template_miner.add_log_message(clean_log)
        template = result["template_mined"]
        template_count[template] += 1
        log_template_map.append({
            "原始日志": log,
            "模板内容": template
        })

    # 4. 生成模板结果（关联预定义的类型、语义类别、标签编码）
    template_def = pd.read_csv("local_template_def.csv")
    final_templates = []
    template_id = 1
    for template, count in template_count.items():
        # 匹配预定义模板（通过 REMARK 关键词关联，简化匹配逻辑）
        remark_match = re.search(r'REMARK: ([^|]+)', template)
        remark = remark_match.group(1) if remark_match else "未知"

        # 关联预定义模板的元信息
        matched_def = template_def[template_def["模板内容"].str.contains(remark, na=False)]
        if not matched_def.empty:
            template_type = matched_def["模板类型"].iloc[0]
            semantic_category = matched_def["语义类别"].iloc[0]
            label_code = matched_def["标签编码"].iloc[0]
        else:
            # 未匹配到预定义模板时的默认值
            template_type = "正常" if "未到账" not in remark and "超时" not in remark else "异常"
            semantic_category = f"自动分类-{remark}"
            label_code = -1

        # 检查是否包含合规字段（TRANS_ID、USER_ID、STATUS）
        required_fields = ["TRANS_ID", "USER_ID", "STATUS"]
        has_required = all(field in template for field in required_fields)

        final_templates.append({
            "模板ID": f"TPL_{template_id:04d}",
            "模板内容": template,
            "日志数量": count,
            "模板类型": template_type,
            "语义类别": semantic_category,
            "标签编码": label_code,
            "包含合规字段": has_required
        })
        template_id += 1

    # 5. 保存结果（保持与原有脚本一致的输出格式，无缝衔接后续流程）
    final_template_df = pd.DataFrame(final_templates)
    final_template_df.to_csv("local_extracted_templates.csv", index=False, encoding="utf-8-sig")

    # 保存日志-模板映射（用于后续序列构建）
    log_template_df = pd.DataFrame(log_template_map)
    log_template_df.to_csv("local_log_template_map.csv", index=False, encoding="utf-8-sig")

    # 6. 输出统计信息
    print("\n" + "=" * 50)
    print("Drain3 模板提取结果统计")
    print("=" * 50)
    print(f"总模板数：{len(final_template_df)}个")
    print(f"正常模板数：{len(final_template_df[final_template_df['模板类型'] == '正常'])}个")
    print(f"异常模板数：{len(final_template_df[final_template_df['模板类型'] == '异常'])}个")
    print(
        f"合规模板占比：{len(final_template_df[final_template_df['包含合规字段'] == True]) / len(final_template_df) * 100:.2f}%")
    print(f"平均每个模板对应日志数：{sum(template_count.values()) / len(template_count):.1f}条")
    print("\n提取结果保存至：")
    print("- 模板详情：local_extracted_templates.csv")
    print("- 日志-模板映射：local_log_template_map.csv")


# -------------------------- 执行入口 --------------------------
if __name__ == "__main__":
    extract_templates_with_drain3()