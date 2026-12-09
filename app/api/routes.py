import os
import json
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
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = init_llm()
    return _llm


def _get_vectorstore(document_id: int):
    doc = get_document(document_id)
    if not doc:
        # 明确抛出 404
        raise HTTPException(status_code=404, detail=f"文档 ID {document_id} 不存在")

    persist_dir = os.path.join(BASE_DIR, "chroma_uploads", f"chroma_db_{doc['file_hash']}")
    if not os.path.exists(persist_dir):
        raise HTTPException(status_code=404, detail=f"文档向量库丢失，请重新上传 PDF")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)


# ... ping 和 /chat 接口保持不变 ...

@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    logger.info(f"流式请求: {req.question[:50]}, document_id: {req.document_id}")

    # 【关键修复 1】单独捕获 404 等 HTTPException，保留其状态码
    try:
        vectorstore = _get_vectorstore(req.document_id)
        llm = _get_llm()
    except HTTPException as he:
        # 重新抛出 HTTPException，FastAPI 会按对应的状态码返回
        raise he
    except Exception as e:
        logger.error(f"流式接口初始化失败: {str(e)}")
        raise HTTPException(status_code=500, detail="服务内部异常")

    # 包装一层生成器，负责捕获流式过程中的异常并格式化 SSE
    async def event_generator():
        try:
            # 假设 ask_stream 是一个异步生成器，每次 yield 一段 token
            async for token in ask_stream(vectorstore, llm, req.question, k=req.k, document_id=req.document_id):
                # 【关键修复 2】按标准 SSE 格式返回：data: 内容\n\n
                # 如果 token 是复杂对象，可以用 json.dumps
                if isinstance(token, str):
                    yield f"data: {token}\n\n"
                else:
                    yield f"data: {json.dumps(token, ensure_ascii=False)}\n\n"

            # 发送结束标志（可选，视前端实现而定）
            yield "event: done\ndata: [DONE]\n\n"

        except Exception as e:
            logger.error(f"流式生成过程中发生异常: {str(e)}")
            # 【关键修复 3】异常时返回错误事件，而不是直接断开连接
            error_msg = json.dumps({"error": str(e)}, ensure_ascii=False)
            yield f"event: error\ndata: {error_msg}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # 防止 Nginx 等代理缓冲流
        }
    )