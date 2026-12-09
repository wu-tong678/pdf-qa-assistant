from langchain_classic.chains import RetrievalQA
from database.repository import save_qa_history
from core.logging import logger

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
    """
    # 1. 检索
    try:
        docs = vectorstore.similarity_search(question, k=k)
        context = "\n\n".join([d.page_content for d in docs])
    except Exception as e:
        logger.error(f"检索向量库失败: {e}")
        # 检索失败直接抛出异常，让 FastAPI 的 SSE 包装器捕获并返回 event: error
        raise e

    # 2. 拼 prompt
    prompt = f"""基于以下资料回答问题：
    {context}

    问题：{question}
    """

    # 3. 变量用于收集完整答案
    full_answer = ""

    # 4. 流式调用 LLM
    try:
        async for chunk in llm.astream(prompt):
            content = chunk.content
            if content:
                full_answer += content
                yield content
    except Exception as e:
        logger.error(f"LLM 流式生成失败: {e}")
        raise e
    finally:
        # 5. 【关键修改】使用 finally 确保即使客户端断开连接，也会尝试保存已生成的内容
        if document_id is not None and full_answer:
            try:
                save_qa_history(document_id, question, full_answer)
                logger.info(f"流式问答历史保存成功，document_id: {document_id}")
            except Exception as db_err:
                # 数据库写入失败，记录日志，但不影响已经完成的流式输出
                logger.error(f"流式问答保存数据库失败: {db_err}")