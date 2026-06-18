from __future__ import annotations

import json
import logging
from typing import Any

from ..config import get_settings
from ..models import Answer

logger = logging.getLogger(__name__)


def _conn():
    import psycopg

    settings = get_settings()
    if not settings.database_url:
        return None
    return psycopg.connect(settings.database_url, autocommit=True)


def log_query(user_id: str | None, query: str, answer: Answer) -> None:
    conn = _conn()
    if conn is None:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO query_log (user_id, query, answer, model_used, plan, citations, verdict)
                VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
                """,
                (
                    user_id,
                    query,
                    answer.text,
                    answer.model_used,
                    json.dumps(answer.plan.model_dump(mode="json")) if answer.plan else None,
                    json.dumps([c.model_dump(mode="json") for c in answer.citations]),
                    answer.verification.verdict.value if answer.verification else None,
                ),
            )
    except Exception:
        logger.exception("Failed to persist query_log entry")
    finally:
        conn.close()


def record_upload(
    user_id: str | None,
    file_name: str,
    s3_url: str,
    s3_key: str,
    chunks_indexed: int,
) -> None:
    conn = _conn()
    if conn is None or not user_id:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO uploaded_files (user_id, file_name, s3_url, s3_key, chunks_indexed)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (user_id, file_name, s3_url, s3_key, chunks_indexed),
            )
    except Exception:
        logger.exception("Failed to persist uploaded_files entry")
    finally:
        conn.close()
