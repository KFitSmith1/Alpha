from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

from ..config import get_settings

logger = logging.getLogger(__name__)


def mirror_upload_to_s3(local_path: Path, user_id: str | None = None) -> tuple[str, str] | None:
    """Mirror a local upload to InsForge S3. Returns (url, key) or None if disabled."""
    settings = get_settings()
    if not settings.s3_configured:
        return None

    key = f"uploads/{user_id or 'anonymous'}/{uuid4().hex}_{local_path.name}"

    try:
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
        client.upload_file(str(local_path), settings.s3_bucket, key)
    except Exception:
        logger.exception("Failed to mirror %s to InsForge S3", local_path.name)
        return None

    base = settings.insforge_url.rstrip("/") if settings.insforge_url else settings.s3_endpoint_url
    url = f"{base}/api/storage/buckets/{settings.s3_bucket}/objects/{key}"
    return url, key
