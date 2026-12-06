
from sqlalchemy import text

from database.connection import engine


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
    """同一 PDF 已存在时复用原 document_id，否则创建新记录。"""
    document = get_document_by_hash(file_hash)
    if document:
        return document["id"]
    return create_document(file_name, file_hash, chunk_count)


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
