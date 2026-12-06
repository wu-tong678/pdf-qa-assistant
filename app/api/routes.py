import os
from fastapi import APIRouter, HTTPException
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from core.logging import logger
from app.schemas.chat import ChatRequest, ChatResponse
from services.llm import init_llm
from fastapi.responses import StreamingResponse
from services.rag import ask, ask_stream
from database.repository import get_document, save_qa_history

load_dotenv()

router = APIRouter()

# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 1. 保留 LLM 的全局懒加载（因为 LLM 是通用的，不需要每个文档重建）
_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = init_llm()
    return _llm


# 2. 新增：根据 document_id 动态加载专属的 Chroma 向量库
def _get_vectorstore(document_id: int):
    """根据 document_id 从数据库查出 file_hash，定位对应的 Chroma 目录"""
    # 去 MySQL 查这个文档存不存在
    doc = get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"文档 ID {document_id} 不存在")

    # 拼出 pdf.py 里创建的目录：chroma_uploads/chroma_db_{file_hash}
    persist_dir = os.path.join(BASE_DIR, "chroma_uploads", f"chroma_db_{doc['file_hash']}")

    # 检查文件夹是否真的存在
    if not os.path.exists(persist_dir):
        raise HTTPException(status_code=404, detail=f"文档向量库丢失，请重新上传 PDF")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)


@router.get("/ping")
def ping():
    return {"message": "pong"}


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    logger.info(f"收到问题: {req.question[:50]}, document_id: {req.document_id}")

    try:
        # 3. 分别获取专属的向量库和全局的 LLM
        vectorstore = _get_vectorstore(req.document_id)
        llm = _get_llm()

        answer, _ = ask(
            vectorstore,
            llm,
            req.question,
            k=req.k
        )

        # 保存问答历史到 MySQL
        save_qa_history(
            req.document_id,
            req.question,
            answer
        )

        logger.info(f"返回答案: {answer[:50]}")
        return ChatResponse(answer=answer)

    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"问答处理失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    logger.info(f"流式请求: {req.question[:50]}, document_id: {req.document_id}")

    try:
        vectorstore = _get_vectorstore(req.document_id)
        llm = _get_llm()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # 4. 将 document_id 传给 ask_stream，以便在流结束内部保存历史
    return StreamingResponse(
        ask_stream(vectorstore, llm, req.question, k=req.k, document_id=req.document_id),
        media_type="text/event-stream"
    )