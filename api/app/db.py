"""SQLAlchemy 2.0 engine + session factory."""
from collections.abc import Iterator
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import settings

connect_args = {"check_same_thread": False} if settings.db_url.startswith("sqlite") else {}
engine = create_engine(settings.db_url, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def ensure_columns() -> None:
    """Lightweight idempotent migration for SQLite — add columns that postdate
    the original schema. create_all() never alters an existing table, so new
    nullable columns must be added explicitly. No-op when already present."""
    insp = inspect(engine)
    if "claims" not in insp.get_table_names():
        return  # fresh DB — create_all will build the full schema
    existing = {c["name"] for c in insp.get_columns("claims")}
    additions = {
        "reviewer_feedback": "VARCHAR(16)",
    }
    with engine.begin() as conn:
        for name, ddl in additions.items():
            if name not in existing:
                conn.execute(text(f"ALTER TABLE claims ADD COLUMN {name} {ddl}"))


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
