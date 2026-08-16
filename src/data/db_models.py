"""
SQLAlchemy ORM models for the application''s row-based OLTP tables --
users, live ratings, revoked tokens. Distinct from the analytical
dimensional warehouse tables (fact_ratings, dim_movie, dim_user) built
via dbt -- this is the transactional side of the same Postgres
instance, using a separate app schema.
"""
import os
from datetime import datetime, timezone

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DB_HOST = os.environ.get("RECS_DB_HOST", "localhost")
DB_PORT = os.environ.get("RECS_DB_PORT", "5433")
DB_PASSWORD = os.environ.get("RECS_DB_PASSWORD", "recs_password")

if DB_HOST.startswith("/"):
    # Cloud SQL Unix socket connection (Cloud Run). The socket path
    # itself contains colons (/cloudsql/project:region:instance), which
    # breaks a normal host:port URL -- must be passed as a query param
    # instead. The earlier f"...@{DB_HOST}:{DB_PORT}/..." format silently
    # produced a malformed URL that psycopg2 could not parse, and it
    # fell back to its OWN default socket location entirely, ignoring
    # our value -- confirmed by the real error showing
    # /var/run/postgresql/.s.PGSQL.5432 (psycopg2's default), not our
    # intended path at all.
    DATABASE_URL = f"postgresql+psycopg2://recs_user:{DB_PASSWORD}@/amazon_recs?host={DB_HOST}"
else:
    DATABASE_URL = f"postgresql+psycopg2://recs_user:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/amazon_recs"

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class User(Base):
    __tablename__ = "app_users"

    id = Column(Integer, primary_key=True)
    email = Column(String, unique=True, nullable=False, index=True)
    hashed_password = Column(String, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    ratings = relationship("AppRating", back_populates="user")


class AppRating(Base):
    """Ratings given inside the live app -- distinct from the historical
    Amazon Reviews dataset in fact_ratings."""
    __tablename__ = "app_ratings"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("app_users.id"), nullable=False)
    parent_asin = Column(String, nullable=False)
    rating = Column(Float, nullable=False)
    rated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    user = relationship("User", back_populates="ratings")


class RevokedToken(Base):
    """JWTs are stateless by design -- 'sign out' needs an explicit
    revocation list, otherwise a token stays valid until natural
    expiry even after the user clicks sign out."""
    __tablename__ = "revoked_tokens"

    id = Column(Integer, primary_key=True)
    token = Column(String, unique=True, nullable=False, index=True)
    revoked_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()