import hashlib
import os


def text_hash(text: str) -> str:
    """生成文本的MD5哈希值，作为唯一标识"""
    # 统一文本格式（去除首尾空格、换行符），避免格式差异导致的哈希值不同
    text = text.strip().replace("\n", "").replace("\r", "")
    # 生成MD5哈希值
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def deduplicate_corpus(input_path: str, output_path: str):
    """
    语料去重
    :param input_path: 原始语料文件路径（每行一条文本）
    :param output_path: 去重后语料保存路径
    """
    # 存储已出现的文本哈希值
    hash_set = set()
    # 统计去重前后的文本数量
    total_count = 0
    dedup_count = 0

    with open(input_path, "r", encoding="utf-8") as f_in, open(output_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            total_count += 1
            # 跳过空行
            if not line.strip():
                continue
            # 生成哈希值
            text_h = text_hash(line)
            if text_h not in hash_set:
                hash_set.add(text_h)
                f_out.write(line)
                dedup_count += 1

    print(f"原始文本总数：{total_count}")
    print(f"去重后文本总数：{dedup_count}")
    print(f"剔除重复文本数：{total_count - dedup_count}")


# 示例调用（假设原始语料为jin_yong.txt，每行一段文本）
if __name__ == "__main__":
    input_file = "jin_yong.txt"
    output_file = "jin_yong_dedup.txt"
    deduplicate_corpus(input_file, output_file)