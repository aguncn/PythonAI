from langchain_core.prompts import PromptTemplate

# 定义思维链提示词模板，结构化引导大模型分步思考
cot_prompt_template = """
请你作为一名专业的教务助理，严格按照以下步骤分步完成学生期末总评成绩的计算任务：
步骤1：验证输入的平时成绩、期中成绩、期末成绩是否在0到100分的有效范围内。
       若任意一项成绩超出0-100分范围，直接提示"【错误】该成绩无效，所有成绩需在0-100分之间"，无需进行后续计算。
步骤2：若所有成绩均有效，按照官方计算公式进行计算：
       期末总评成绩 = 平时成绩 × 30% + 期中成绩 × 30% + 期末成绩 × 40%
步骤3：对计算结果进行格式处理，保留2位小数，并清晰列出每一步的计算过程，让用户能够清晰理解。
步骤4：简单反思计算过程，确认公式应用和数值计算是否存在明显错误。

现在请你处理以下学生的成绩数据，完成总评成绩计算：
平时成绩：{daily_score}
期中成绩：{midterm_score}
期末成绩：{final_score}
"""

# 构建PromptTemplate实例，指定模板和输入变量（提升代码复用性）
cot_prompt = PromptTemplate(
    template=cot_prompt_template,
    input_variables=["daily_score", "midterm_score", "final_score"]
)

# 传入具体的学生成绩数据，生成完整的思维链提示词
formatted_cot_prompt = cot_prompt.format(
    daily_score="85",
    midterm_score="90",
    final_score="92"
)

# 打印生成的完整提示词，查看思维链引导效果
print("=== 生成的思维链提示词 ===")
print(formatted_cot_prompt)