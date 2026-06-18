from __future__ import annotations

from dataclasses import dataclass

import httpx

from ..config import get_settings


@dataclass(frozen=True)
class InsForgeUser:
    id: str
    email: str | None = None


async def verify_access_token(token: str) -> InsForgeUser | None:
    """Validate an InsForge access token via /api/auth/sessions/current."""
    settings = get_settings()
    if not settings.insforge_url or not token:
        return None

    headers = {"Authorization": f"Bearer {token}"}
    if settings.insforge_anon_key:
        headers["apikey"] = settings.insforge_anon_key

    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            resp = await client.get(
                f"{settings.insforge_url.rstrip('/')}/api/auth/sessions/current",
                headers=headers,
            )
        except httpx.HTTPError:
            return None
        if resp.status_code != 200:
            return None
        payload = resp.json()
        user = payload.get("user") or payload
        user_id = user.get("id") or user.get("sub")
        if not user_id:
            return None
        return InsForgeUser(id=str(user_id), email=user.get("email"))


async def sign_in(email: str, password: str) -> dict:
    settings = get_settings()
    headers = {"Content-Type": "application/json"}
    if settings.insforge_anon_key:
        headers["apikey"] = settings.insforge_anon_key

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            f"{settings.insforge_url.rstrip('/')}/api/auth/sessions",
            headers=headers,
            json={"email": email, "password": password},
        )
        if resp.status_code >= 400:
            detail = resp.json().get("message") or resp.json().get("error") or resp.text
            raise ValueError(detail)
        return resp.json()
