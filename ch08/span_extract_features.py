# 传统机器学习：手动提取特征识别垃圾邮件（含特征工程细节和噪声处理）
import re

def extract_features(email):
    # 人工定义特征：关键词、邮件长度、发件人、是否含链接、特殊符号占比
    # 1. 关键词特征（扩展更多垃圾邮件常见关键词）
    spam_keywords = ["中奖", "汇款", "免费", "领取", "手续费", "限时", "福利", "点击", "转账", "验证码"]
    has_keyword = sum(1 for keyword in spam_keywords if keyword in email) / len(spam_keywords)  # 归一化关键词匹配数

    # 2. 邮件长度特征（处理极端值）
    email_length = len(email)
    normalized_length = min(email_length / 1000, 2.0)  # 超过2000字按2.0计算，避免极端值影响

    # 3. 发件人特征（扩展陌生域名判断）
    unknown_domains = ["@unknown.com", "@qq.com.cn", "@163.net.cn", "@tempmail.org"]
    is_unknown_sender = 1 if any(domain in email.split("@")[-1] for domain in unknown_domains) else 0

    # 4. 链接特征（用正则匹配URL）
    has_link = 1 if re.search(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+',
                              email) else 0

    # 5. 特殊符号特征（垃圾邮件常含大量特殊符号）
    special_chars = r'!@#$%^&*()_+-=[]{}|;:,.<>?~'
    char_ratio = sum(1 for c in email if c in special_chars) / len(email) if len(email) > 0 else 0

    return [has_keyword, normalized_length, is_unknown_sender, has_link, char_ratio]
