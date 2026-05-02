# 导入必要的库（均为已安装的依赖库，体现工具聚焦性）
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate

# 步骤1：准备模拟的AI论文摘要数据（私有数据，大模型未包含）
ai_paper_texts = [
    "论文标题：《LangChain: A Framework for Building LLM-Powered Applications》\n摘要：本文提出了LangChain框架，该框架为构建基于大模型的应用提供了完整的工具链，包括提示词工程、工具调用、检索增强生成等核心功能，尤其适合大模型智能体的开发，该论文发表于2023年NeurIPS顶会，作者为Harrison Chase。",
    "论文标题：《AutoGPT: Autonomous AI Agents with GPT-4》\n摘要：AutoGPT是首个开源的自主大模型智能体框架，它能够自主完成复杂任务，无需人类持续干预，通过自我规划、自我反思、工具调用等能力，在办公自动化、科研辅助等场景展现出巨大潜力，该项目于2023年3月在GitHub开源，截至2024年1月，星标数超过15万。",
    "论文标题：《Retrieval-Augmented Generation for Large Language Models》\n摘要：RAG技术有效解决了大模型的知识过时和幻觉问题，通过检索外部知识库，大模型能够生成更准确、更全面的回答，该技术已成为大模型应用和智能体开发的核心组件之一，发表于2024年ICML顶会，由Meta AI团队主导研究。"
]

# 步骤2：文本分割（将长文本分割为短片段，提升检索准确性）
# 初始化文本分割工具，设置分割参数
text_splitter = CharacterTextSplitter(
    separator="\n",  # 按换行符分割文本
    chunk_size=200,  # 每个文本片段的最大长度（字符数）
    chunk_overlap=20  # 相邻文本片段的重叠长度，保持上下文连贯性
)

# 对所有论文摘要进行分割，生成文本片段列表
paper_chunks = text_splitter.split_text("\n".join(ai_paper_texts))

# 步骤3：初始化嵌入模型（基于Sentence-Transformers，PyTorch后端）
model_path = "./all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(
    model_name=model_path  # 轻量级预训练嵌入模型，适合本地运行
)

# 步骤4：构建Chroma向量数据库，将文本片段存入数据库并持久化
# persist_directory：指定数据库本地存储路径，关闭程序后数据不丢失
db = Chroma.from_texts(
    texts=paper_chunks,  # 分割后的文本片段列表
    embedding=embeddings,  # 初始化的嵌入模型
    persist_directory="./chroma_ai_papers"  # 本地存储路径
)

# 步骤5：构建检索器，设置返回最相关的2个文本片段（top-k=2）
retriever = db.as_retriever(search_kwargs={"k": 2})

# 步骤6：模拟用户查询，检索相关论文片段
user_query = "请介绍一下LangChain框架的核心价值和发表情况"
relevant_papers = retriever.invoke(user_query)

# 步骤7：构建RAG提示词模板，整合查询和检索到的上下文
rag_prompt_template = """
请你作为一名AI领域研究员，严格基于以下检索到的论文摘要信息，回答用户的问题。
注意：
1.  仅使用检索到的信息进行回答，不要编造任何额外的内容；
2.  若检索到的信息不足，直接提示「暂无足够相关的论文信息」；
3.  回答结构清晰，重点突出，包含论文标题、核心价值、发表情况等关键信息。

=== 检索到的论文信息 ===
{relevant_context}

=== 用户问题 ===
{user_query}
"""

# 构建PromptTemplate实例（复用已有工具，体现知识传承性）
rag_prompt = PromptTemplate(
    template=rag_prompt_template,
    input_variables=["relevant_context", "user_query"]
)

# 整理检索到的论文信息为字符串格式
relevant_context = "\n\n".join([doc.page_content for doc in relevant_papers])

# 生成完整的RAG提示词，可直接传入大模型获取最终回答
formatted_rag_prompt = rag_prompt.format(
    relevant_context=relevant_context,
    user_query=user_query
)

# 打印结果，查看检索效果和RAG提示词
print("=== 检索到的相关论文片段 ===")
for i, doc in enumerate(relevant_papers):
    print(f"{i+1}. {doc.page_content}\n")

print("=== 生成的RAG提示词（可传入大模型获取最终回答）===")
print(formatted_rag_prompt)