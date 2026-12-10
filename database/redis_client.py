# database/redis_client.py
import os
import redis
from dotenv import load_dotenv
from core.logging import logger

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", None)

# 创建一个全局的 Redis 连接池
try:
    redis_pool = redis.ConnectionPool(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        password=REDIS_PASSWORD,
        decode_responses=True,  # 自动解码，这样读出来就是字符串而不是 bytes
        socket_connect_timeout=2, # 连接超时时间，防止 Redis 挂了卡住整个应用
    )
    redis_client = redis.Redis(connection_pool=redis_pool)
    # 尝试 ping 一下，测试连接
    redis_client.ping()
    logger.info(f"✅ 成功连接到 Redis: {REDIS_HOST}:{REDIS_PORT}")
except Exception as e:
    logger.error(f"❌ 无法连接到 Redis: {e}")
    redis_client = None


def get_redis():
    """获取 Redis 客户端实例，如果未连接则返回 None"""
    return redis_client


def test_connection():
    """专门用于测试 Redis 连通性的函数"""
    client = get_redis()
    if client:
        try:
            client.set("test_connection", "success", ex=10)
            val = client.get("test_connection")
            if val == "success":
                logger.info("✅ Redis 读写测试成功！")
                return True
        except Exception as e:
            logger.error(f"❌ Redis 读写测试失败: {e}")
    return False