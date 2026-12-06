
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# 加载项目根目录下的 .env
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# 读取数据库配置
db_user = os.getenv("MYSQL_USER")
db_password = os.getenv("MYSQL_PASSWORD")
db_host = os.getenv("MYSQL_HOST", "localhost")
db_port = int(os.getenv("MYSQL_PORT", "3306"))
db_name = os.getenv("MYSQL_DATABASE")

if not all([db_user, db_password, db_name]):
    raise ValueError("数据库配置不完整，请检查 .env 文件")

# 创建数据库连接地址
DATABASE_URL = URL.create(
    drivername="mysql+pymysql",
    username=db_user,
    password=db_password,
    host=db_host,
    port=db_port,
    database=db_name,
    query={"charset": "utf8mb4"}
)

# 创建 Engine
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    echo=False
)


# 测试数据库连接
def test_connection():
    with engine.connect() as conn:
        result = conn.execute(text("SELECT DATABASE()"))
        print("当前连接的数据库：", result.scalar())

        result = conn.execute(text("SELECT 1"))
        print("连接测试结果：", result.scalar())


if __name__ == "__main__":
    test_connection()
