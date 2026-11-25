"""Upload local files to Open WebUI ``POST /api/v1/files``."""

from __future__ import annotations

import logging
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UploadedOpenWebUIFile:
    id: str
    filename: str
    local_path: str
    raw: dict[str, Any] | None = None


def _mime_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def _parse_file_id(payload: dict[str, Any]) -> str | None:
    if not payload:
        return None
    if isinstance(payload.get("id"), str) and payload["id"]:
        return payload["id"]
    data = payload.get("data")
    if isinstance(data, dict) and isinstance(data.get("id"), str) and data["id"]:
        return data["id"]
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict) and isinstance(first.get("id"), str) and first["id"]:
            return first["id"]
    return None


async def upload_file_to_openwebui(
    *,
    base_url: str,
    bearer_token: str,
    file_path: Path,
) -> UploadedOpenWebUIFile:
    """Upload one file; returns Open WebUI file id."""
    import httpx

    url = base_url.rstrip("/") + "/api/v1/files/"
    mime = _mime_type(file_path)
    headers = {"Authorization": f"Bearer {bearer_token}"}
    async with httpx.AsyncClient(timeout=120.0) as client:
        with file_path.open("rb") as handle:
            response = await client.post(
                url,
                headers=headers,
                files={"file": (file_path.name, handle, mime)},
            )
        response.raise_for_status()
        payload = response.json()
    file_id = _parse_file_id(payload if isinstance(payload, dict) else {})
    if not file_id:
        raise ValueError("Open WebUI upload response missing file id")
    return UploadedOpenWebUIFile(
        id=file_id,
        filename=file_path.name,
        local_path=str(file_path),
        raw=payload if isinstance(payload, dict) else None,
    )


async def upload_generated_images(
    paths: list[Path],
    *,
    base_url: str,
    bearer_token: str,
) -> list[UploadedOpenWebUIFile]:
    """Upload each path; skips failures with a log line."""
    uploaded: list[UploadedOpenWebUIFile] = []
    for path in paths:
        try:
            item = await upload_file_to_openwebui(
                base_url=base_url,
                bearer_token=bearer_token,
                file_path=path,
            )
            uploaded.append(item)
        except Exception as exc:
            logger.warning(
                "openwebui upload failed for %s: %s",
                path,
                exc.__class__.__name__,
            )
    return uploaded