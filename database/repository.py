from sqlalchemy import text
from database.connection import engine
from sqlalchemy.exc import IntegrityError


def get_document_by_hash(file_hash: str):
    """根据文件哈希查询文档，不存在则返回 None。"""
    with engine.connect() as conn:
        result = conn.execute(
            text("""
                SELECT id, file_name, file_hash, chunk_count, created_at
                FROM documents
                WHERE file_hash = :file_hash
            """),
            {"file_hash": file_hash}
        )
        row = result.mappings().first()
        return dict(row) if row else None


def create_document(file_name: str, file_hash: str, chunk_count: int) -> int:
    """创建文档记录并返回 document_id。"""
    with engine.begin() as conn:
        result = conn.execute(
            text("""
                INSERT INTO documents (file_name, file_hash, chunk_count)
                VALUES (:file_name, :file_hash, :chunk_count)
            """),
            {
                "file_name": file_name,
                "file_hash": file_hash,
                "chunk_count": chunk_count,
            }
        )
        return result.lastrowid


def get_or_create_document(file_name: str, file_hash: str, chunk_count: int) -> int:
    """同一 PDF 已存在时复用原 document_id，否则创建新记录。处理并发冲突。"""
    document = get_document_by_hash(file_hash)
    if document:
        return document["id"]

    try:
        return create_document(file_name, file_hash, chunk_count)
    except IntegrityError:
        # 发生并发冲突（别人刚刚插入了相同 hash），回滚并重新查询
        document = get_document_by_hash(file_hash)
        if document:
            return document["id"]
        raise  # 如果依然查不到，说明是其他完整性错误，抛出异常


def update_document_chunk_count(document_id: int, chunk_count: int):
    """更新文档的 chunk 数量（用于补齐或修正）。"""
    with engine.begin() as conn:
        conn.execute(
            text("""
                UPDATE documents
                SET chunk_count = :chunk_count
                WHERE id = :document_id
            """),
            {"document_id": document_id, "chunk_count": chunk_count}
        )


def delete_document(document_id: int):
    """删除文档记录（备用，用于处理失败后的清理）。"""
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM documents WHERE id = :document_id"),
            {"document_id": document_id}
        )

def get_document(document_id: int):
    """根据 document_id 查询文档。"""
    with engine.connect() as conn:
        result = conn.execute(
            text("""
                SELECT id, file_name, file_hash, chunk_count, created_at
                FROM documents
                WHERE id = :document_id
            """),
            {"document_id": document_id}
        )
        row = result.mappings().first()
        return dict(row) if row else None


def save_qa_history(document_id: int, question: str, answer: str):
    """保存一条问答记录。"""
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO qa_history (document_id, question, answer)
                VALUES (:document_id, :question, :answer)
            """),
            {
                "document_id": document_id,
                "question": question,
                "answer": answer,
            }
        )


def get_qa_history(document_id: int):
    """查询指定 PDF 的问答历史，最新记录在前。"""
    with engine.connect() as conn:
        result = conn.execute(
            text("""
                SELECT id, document_id, question, answer, created_at
                FROM qa_history
                WHERE document_id = :document_id
                ORDER BY created_at DESC, id DESC
            """),
            {"document_id": document_id}
        )
        return [dict(row) for row in result.mappings()]


def clear_qa_history(document_id: int):
    """清空指定 PDF 的问答历史。"""
    with engine.begin() as conn:
        conn.execute(
            text("""
                DELETE FROM qa_history
                WHERE document_id = :document_id
            """),
            {"document_id": document_id}
        )
