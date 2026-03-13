import os
import sqlite3
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from .models import Base

# =====================================================================
# Khởi tạo Database Connectors cho V5.1 (SQLite với vector text đơn giản nếu chưa có Postgres)
# Nếu bạn cài PostgreSQL pgvector, chỉ cần thay thế chuỗi kết nối.
# Để dễ demo, chúng ta sẽ dùng SQLITE + Pickle Vectors để demo. 
# Nhưng do Models đang dùng UUID/Vector của PG, ta fix lại cho SQLite hỗ trợ nếu chạy nội bộ:
# =====================================================================
def get_engine_and_session(db_url="postgresql://postgres:mysecretpassword@localhost:5432/ace_playbook_v5"):
    # Bật pgvector support cho PostgreSQL
    engine = create_engine(db_url)
    
    # Tạo bảng
    Base.metadata.create_all(engine)
    
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, SessionLocal()
