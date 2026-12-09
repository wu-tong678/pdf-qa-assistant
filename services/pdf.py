import os
import hashlib
import tempfile
import logging
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from database.repository import get_or_create_document, update_document_chunk_count, delete_document

load_dotenv()
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_BASE = os.path.join(BASE_DIR, "chroma_uploads")
os.makedirs(CHROMA_BASE, exist_ok=True)


def _get_embeddings():
    return OllamaEmbeddings(model="nomic-embed-text")


def process_pdf(file_content: bytes, file_name: str):
    """
    处理上传的 PDF。
    返回: (vectorstore, chunk_count, document_id)
    """
    file_hash = hashlib.md5(file_content).hexdigest()
    persist_dir = os.path.join(CHROMA_BASE, f"chroma_db_{file_hash}")

    embeddings = _get_embeddings()

    # 1. 已存在则直接加载（加上防破损检查）
    if os.path.exists(persist_dir):
        try:
            vectorstore = Chroma(
                persist_directory=persist_dir,
                embedding_function=embeddings
            )
            # 强制检查集合是否为空，防止上一次失败留下空文件夹
            chunk_count = vectorstore._collection.count()
            if chunk_count > 0:
                document_id = get_or_create_document(file_name, file_hash, chunk_count)
                return vectorstore, chunk_count, document_id
            else:
                logger.warning(f"发现空的向量库文件夹 {persist_dir}，准备重新处理。")
        except Exception as e:
            logger.warning(f"加载已有向量库失败: {e}，准备重新处理。")

    # 2. 首次处理（或修复破损的库）
    tmp_path = None
    document_id = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", dir=BASE_DIR) as tmp_file:
            tmp_file.write(file_content)
            tmp_path = tmp_file.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)

        if not chunks:
            raise ValueError("PDF 解析后没有产生任何文本块。")

        vectorstore = Chroma(
            embedding_function=embeddings,
            persist_directory=persist_dir
        )

        BATCH_SIZE = 64
        success_count = 0
        failed_count = 0

        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            try:
                vectorstore.add_documents(batch)
                success_count += len(batch)
            except Exception as e:
                logger.error(f"批次插入失败，尝试逐条插入: {e}")
                # 单批失败则逐条重试
                for doc in batch:
                    try:
                        vectorstore.add_documents([doc])
                        success_count += 1
                    except Exception as inner_e:
                        failed_count += 1
                        logger.error(f"单条向量写入失败: {inner_e}")

        # 【阶段3 重点】不允许不完整的向量库被当作完整结果
        if failed_count > 0:
            logger.error(f"向量化过程有 {failed_count} 条失败，准备回滚。")
            # 清理可能写入的部分数据（删掉这个持久化目录）
            # 注意：如果你使用的是 Chroma 0.4+，可能需要先释放对象
            raise RuntimeError(f"向量化失败，有 {failed_count} 个文本块未能写入数据库。")

        chunk_count = vectorstore._collection.count()
        if chunk_count == 0:
             raise RuntimeError("向量库中没有任何数据写入。")

        # 写入 MySQL
        document_id = get_or_create_document(file_name, file_hash, chunk_count)
        # 如果之前有记录但数量不对（比如并发修改），更新一下
        update_document_chunk_count(document_id, chunk_count)

        return vectorstore, chunk_count, document_id

    except Exception as e:
        logger.error(f"处理 PDF 失败: {e}")
        # 如果 MySQL 已经插入了记录，但向量化失败，需要清理
        if document_id:
            try:
                delete_document(document_id)
            except Exception:
                pass
        # 清理不完整的向量库目录
        import shutil
        if os.path.exists(persist_dir):
             try:
                 shutil.rmtree(persist_dir)
             except Exception:
                 pass
        raise e  # 向上抛出异常，让 API 层返回 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass