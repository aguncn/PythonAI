from langfuse import Langfuse

langfuse = Langfuse(
    secret_key="sk-lf-c2d2d9e9-a508-45c0-8516-4b2fb8fefcb2",
    public_key="pk-lf-d4aedd12-e0f5-4250-8c7a-5d5ca7ba55b5",
    host="http://192.168.1.118:3000"
)

import time
from dotenv import load_dotenv
from langfuse import get_client
from langfuse import observe

# 加载环境变量
load_dotenv()

# 获取 Langfuse client
langfuse = get_client()


# ---------------------------
# 子函数 1：模拟意图识别
# ---------------------------
@observe(
    name="identify_intent",
    as_type="span",
    capture_input=False,  # 🔑 禁用自动捕获 input
    capture_output=False  # 🔑 改为 True，让装饰器捕获返回值
)
def identify_intent(user_input: str) -> dict:  # 返回字典而不是字符串
    # ✅ as_type="span" → 使用 update_current_span()
    langfuse.update_current_span(input={"query": user_input})
    langfuse.flush()

    time.sleep(0.3)  # 模拟处理延迟

    # 简单逻辑：根据关键词识别意图
    if "支付" in user_input:
        intent = "payment_info"
    elif "订单" in user_input:
        intent = "order_status"
    else:
        intent = "unknown"

    langfuse.update_current_span(output={"intent": intent})
    langfuse.flush()

    # 🔑 直接返回结构化数据，让装饰器捕获为 output
    return {"intent": intent, "raw_intent": intent}


# ---------------------------
# 子函数 2：模拟响应生成
# ---------------------------
@observe(
    name="generate_response",
    as_type="generation",
    capture_input=False,  # 🔑 禁用自动捕获 input
    capture_output=True  # 🔑 改为 True，让装饰器捕获返回值
)
def generate_response(intent_data: dict) -> dict:  # 返回字典
    intent = intent_data.get("intent") or intent_data.get("raw_intent")

    # ✅ as_type="generation" → 使用 update_current_generation()
    langfuse.update_current_generation(input={"intent": intent})
    langfuse.flush()

    time.sleep(0.4)  # 模拟生成延迟

    responses = {
        "payment_info": "我们支持支付宝、微信和信用卡支付。",
        "order_status": "请提供订单号，我帮你查询状态。",
        "unknown": "抱歉，我不太明白您的意思。"
    }
    answer = responses.get(intent, "抱歉，我无法回答。")

    # 🔑 直接返回结构化数据，让装饰器捕获为 output
    return {"generation": answer, "raw_answer": answer}


# ---------------------------
# 主函数：入口业务链
# ---------------------------
@observe(
    name="customer_service_chat",
    as_type="chain",
    capture_input=False,  # 🔑 禁用自动捕获 input
    capture_output=True  # 🔑 改为 True，让装饰器捕获返回值
)
def customer_service_chat(user_input: str) -> dict:  # 返回字典
    # ✅ as_type="chain" → 使用 update_current_span() (chain 是一种 span)
    langfuse.update_current_span(input={"user_input": user_input})
    langfuse.flush()

    # 调用子函数 1：意图识别
    intent_data = identify_intent(user_input)

    # 调用子函数 2：生成响应
    response_data = generate_response(intent_data)

    answer = response_data.get("raw_answer")
    intent = intent_data.get("raw_intent")

    # 🔑 直接返回结构化数据，让装饰器捕获为 output
    return {
        "final_answer": answer,
        "intent": intent,
        "generation": answer
    }


# ---------------------------
# 主程序入口
# ---------------------------
if __name__ == "__main__":
    user_query = "请问你们支持哪些支付方式？"
    result = customer_service_chat(user_query)
    print("AI 回复:", result.get("final_answer"))
