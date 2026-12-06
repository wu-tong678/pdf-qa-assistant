from langchain_classic.chains import RetrievalQA
from database.repository import save_qa_history
def ask(vectorstore, llm, question, k=3):
    """
    检索 + 生成答案。
    - vectorstore: Chroma 向量库实例
    - llm: 大模型实例
    - question: 用户问题
    - k: 检索文档块数量
    返回: (answer, source_documents)
    """
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        ),
        return_source_documents=True
    )
    result = qa.invoke({"query": question})
    return result["result"], result.get("source_documents", [])
async def ask_stream(vectorstore, llm, question, k=3, document_id=None):
    """
    流式版本：逐字返回答案。
    用 async generator 产出 chunk。
    新增 document_id 参数用于流结束后保存问答历史。
    """
    # 1. 检索
    docs = vectorstore.similarity_search(question, k=k)
    context = "\n\n".join([d.page_content for d in docs])

    # 2. 拼 prompt
    prompt = f"""基于以下资料回答问题：
{context}

问题：{question}
"""

    # 3. 新增：定义一个变量，用于在流式输出的过程中，把片段拼成完整答案
    full_answer = ""

    # 4. 流式调用 LLM
    async for chunk in llm.astream(prompt):
        content = chunk.content
        if content:
            full_answer += content  # 收集每一块内容
            yield content           # 发送给前端（FastAPI StreamingResponse）

    # 5. 新增：流式传输结束后（循环结束），把完整问答存入 MySQL
    # 加上 document_id is not None 的判断，是为了兼容旧的测试脚本（比如 evaluate.py）
    if document_id is not None:
        try:
            save_qa_history(document_id, question, full_answer)
        except Exception as e:
            # 使用你 core.logging 里的 logger 记录错误，避免因为数据库写入失败导致流式接口崩溃
            import logging
            logging.getLogger(__name__).error(f"流式问答保存数据库失败: {e}")