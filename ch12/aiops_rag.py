import json
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document

# 加载故障案例并转换为Document
def build_fault_knowledge_base():
    with open("sec_fault_cases.json", "r",  encoding='utf-8') as f:
        cases = json.load(f)

    docs = []
    for case in cases:
        doc_content = f"""
        故障现象：{case['fault_phenomenon']}
        根因分析：{case['root_cause']}
        观测特征：{case['observability_signs']}
        解决方案：{'; '.join(case['solution'])}
        影响范围：{case['impact_scope']}
        """
        docs.append(Document(page_content=doc_content, metadata={"fault_id": case['fault_id']}))

    # 文本分割
    text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    split_docs = text_splitter.split_documents(docs)

    # 构建向量库
    model_path = "./all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_path  # 轻量级预训练嵌入模型，适合本地运行
    )
    vector_db = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory="./chroma_fault_db"
    )
    return vector_db.as_retriever(search_kwargs={"k": 1})


# 初始化RAG检索器
fault_retriever = build_fault_knowledge_base()
print("✅ RAG故障知识库构建完成")