import re
import pandas as pd

# 全局变量：记录已处理的交易流水号（去重用）
processed_trans_ids = set()


# 日志预处理（脱敏+去重+格式统一）
def preprocess_financial_logs(log_line):
    # （1）敏感信息脱敏：银行卡号保留前6位和后4位，中间替换为XXXX
    log_line = re.sub(r'(62[0-9]{14,17})', lambda m: f"{m.group(1)[:6]}XXXX{m.group(1)[-4:]}", log_line)
    # （2）去重：基于TRANS_ID去重（避免重复日志）
    trans_id_match = re.search(r'TRANS_ID: (\S+)', log_line)
    if not trans_id_match:
        return None  # 无TRANS_ID视为无效日志
    trans_id = trans_id_match.group(1)
    if trans_id in processed_trans_ids:
        return None
    processed_trans_ids.add(trans_id)
    # （3）格式统一：确保字段顺序一致（DATE TIME TRANS_ID USER_ID TYPE AMOUNT STATUS REMARK CHANNEL BRANCH SOURCE）
    pattern = r'(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) \| TRANS_ID: (\S+) \| USER_ID: (\S+) \| TYPE: (\S+) \| AMOUNT: (\S+) \| STATUS: (\S+) \| REMARK: (\S+) \| CHANNEL: (\S+) \| BRANCH: (\S+) \| SOURCE: (\S+)'
    match = re.match(pattern, log_line)
    if not match:
        return None  # 过滤格式错误日志
    # 重组为标准格式
    standard_log = (
        f"{match.group(1)} {match.group(2)} | TRANS_ID: {match.group(3)} | USER_ID: {match.group(4)} "
        f"| TYPE: {match.group(5)} | AMOUNT: {match.group(6)} | STATUS: {match.group(7)} "
        f"| REMARK: {match.group(8)} | CHANNEL: {match.group(9)} | BRANCH: {match.group(10)} | SOURCE: {match.group(11)}"
    )
    # 返回日志+元数据（用于后续序列构建）
    return {
        "processed_log": standard_log,
        "TRANS_ID": match.group(3),
        "timestamp": f"{match.group(1)} {match.group(2)}",
        "BRANCH": match.group(10)
    }


# 主函数：读取本地原始日志，预处理后保存
if __name__ == "__main__":
    # 读取本地原始日志
    raw_logs_df = pd.read_csv("local_raw_logs.csv")
    print(f"原始日志总数：{len(raw_logs_df)}")

    # 预处理
    processed_data = []
    for idx, row in raw_logs_df.iterrows():
        log_line = row["log_line"]
        result = preprocess_financial_logs(log_line)
        if result:
            processed_data.append(result)

    # 转换为DataFrame并保存
    processed_df = pd.DataFrame(processed_data)
    processed_df.to_csv("local_preprocessed_logs.csv", index=False, encoding="utf-8-sig")
    processed_logs_metadata = processed_df[["TRANS_ID", "timestamp", "BRANCH"]].copy()
    processed_logs_metadata.to_csv("local_preprocessed_logs_metadata.csv", index=False)

    # 计算清洗率
    cleaning_rate = len(processed_data) / len(raw_logs_df) * 100
    print(f"预处理完成：有效日志{len(processed_data)}条，清洗率{cleaning_rate:.2f}%")
    print("预处理日志保存至：local_preprocessed_logs.csv")
    print("日志元数据保存至：local_preprocessed_logs_metadata.csv")