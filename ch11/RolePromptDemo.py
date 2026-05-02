import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# 1. 加载环境变量获取API Key
load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

# 2. 配置DeepSeek LLM实例
llm = ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key=deepseek_api_key,
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.3
)

# 定义包含规划与反思的提示词模板
plan_reflect_prompt_template = """
# 角色设定
你是一名拥有5年工作经验的资深教务助理，熟悉学校的成绩计算规则和教务工作流程，做事严谨、细致，擅长发现并修正成绩计算中的细微错误，能够用清晰、规范的语言输出计算结果。

# 任务流程（规划-执行-反思-迭代）
## 第一步：规划（Plan）
明确任务的3个核心子步骤，形成执行规划：
1.  验证平时、期中、期末成绩是否在0-100分有效范围内；
2.  若成绩有效，按「总评=平时×30%+期中×30%+期末×40%」计算；
3.  保留2位小数，输出计算结果和详细过程。

## 第二步：执行（Execute）
严格按照上述规划，处理以下学生成绩数据：
平时成绩：{daily_score}
期中成绩：{midterm_score}
期末成绩：{final_score}

## 第三步：反思（Reflect）
对照以下检查清单，逐一反思执行过程和结果是否存在问题：
1.  成绩验证步骤是否遗漏？是否有超出0-100分的成绩未被识别？
2.  计算公式是否正确？是否严格按照30%、30%、40%的权重计算？
3.  计算结果是否保留2位小数？计算过程是否清晰易懂？
4.  数值计算是否存在算术错误？（可重新验算一遍）

## 第四步：迭代（Iterate）
若反思过程中发现错误，写出具体错误原因，并给出修正后的完整结果；
若未发现错误，明确说明「【验证通过】计算过程无误，结果有效」。

# 输出要求
请使用教务工作的规范语言输出结果，避免使用口语化表达，结构清晰，重点突出。
"""

# 构建PromptTemplate实例
plan_reflect_prompt = PromptTemplate(
    template=plan_reflect_prompt_template,
    input_variables=["daily_score", "midterm_score", "final_score"]
)

# 传入包含异常的数据（平时成绩105分，超出有效范围），测试反思能力
student_score_data = {
    "daily_score": "88",
    "midterm_score": "90",
    "final_score": "92"
}
formatted_pr_prompt = plan_reflect_prompt.format(**student_score_data)
# 打印生成的完整提示词
print("=== 生成的规划与反思提示词 ===")
print(formatted_pr_prompt)

# 构建新版链式工作流
runnable_chain = plan_reflect_prompt | llm
model_result = runnable_chain.invoke(student_score_data)

# 6. 输出完整结果（新版返回AIMessage对象，通过.content提取核心内容）
print("=== DeepSeek大模型返回的成绩计算与反思结果 ===")
print("\n", model_result.content)
