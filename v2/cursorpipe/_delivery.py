"""Choose MEDIA or Open Terminal for files created during one completion."""

from __future__ import annotations

import base64
import logging
import mimetypes
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cursorpipe._generated_assets import (
    DOCUMENT_EXTENSIONS,
    IMAGE_EXTENSIONS,
    AssetSnapshot,
    find_new_deliverables,
)
from cursorpipe._openwebui_files import UploadedOpenWebUIFile, upload_generated_images

logger = logging.getLogger(__name__)

DELIVERY_MEDIA = "media"
DELIVERY_OPEN_TERMINAL = "open_terminal"

_OPEN_TERMINAL_BASE_URL = "http://open-terminal:8000"
_MAX_IMAGE_EMBED_BYTES = 1_500_000
_UUID = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_OWUI_SYSTEM = "[Open WebUI system prompt for this chat"


@dataclass
class DeliveryResult:
    media_suffix: str = ""
    uploaded: list[UploadedOpenWebUIFile] = field(default_factory=list)
    open_terminal_paths: list[str] = field(default_factory=list)


def delivery_instruction(text: str) -> str:
    """User wording for this turn, without the Open WebUI system-prompt wrapper."""
    source = (text or "").strip()
    if _OWUI_SYSTEM not in source:
        return source
    rest = source.split(_OWUI_SYSTEM, 1)[1]
    if "]\n" in rest:
        rest = rest.split("]\n", 1)[1]
    paragraphs = [part.strip() for part in rest.split("\n\n") if part.strip()]
    if len(paragraphs) > 1:
        return paragraphs[-1]
    return rest.strip()


def user_requests_open_terminal(text: str) -> bool:
    instruction = delivery_instruction(text)
    lowered = instruction.lower()
    if "open terminal" in lowered or "open-terminal" in lowered:
        return True
    return "右側" in instruction or "右欄" in instruction


def classify_delivery(path: Path, user_text: str) -> str | None:
    """Return ``media``, ``open_terminal``, or None when the file is not a deliverable."""
    suffix = path.suffix.lower()
    is_image = suffix in IMAGE_EXTENSIONS
    is_document = suffix in DOCUMENT_EXTENSIONS
    if not is_image and not is_document:
        return None
    if user_requests_open_terminal(user_text):
        return DELIVERY_OPEN_TERMINAL
    if is_document:
        return DELIVERY_OPEN_TERMINAL
    return DELIVERY_MEDIA


def open_terminal_user_id(header: str | None, session_id: str | None) -> str | None:
    """Pure Open WebUI user id. Agent session keys are not user ids."""
    raw_header = (header or "").strip()
    if raw_header and not raw_header.startswith("agent:"):
        user = raw_header.split(":", 1)[0].strip()
        if user and not user.startswith("agent"):
            return user
    session = (session_id or "").strip()
    if not session or session.startswith("agent:"):
        return None
    user = session.split(":", 1)[0].strip()
    if _UUID.fullmatch(user):
        return user
    return None


def home_relative_path(path: Path) -> str:
    """Path under the user home: keep the output/ or reports/ suffix."""
    parts = path.parts
    for marker in ("output", "reports"):
        if marker in parts:
            index = parts.index(marker)
            return str(Path(*parts[index:]))
    return str(Path("output") / path.name)


def media_content_line(base_url: str, file_id: str) -> str:
    return f"MEDIA:{base_url.rstrip('/')}/api/v1/files/{file_id}/content"


def join_media_suffix(text: str, suffix: str) -> str:
    if not suffix:
        return text
    base = text or ""
    if base and not base.endswith("\n"):
        base += "\n"
    return base + suffix


def _image_html(path: Path) -> str | None:
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size > _MAX_IMAGE_EMBED_BYTES:
        logger.warning("open-terminal skip large image %s", path.name)
        return None
    mime, _ = mimetypes.guess_type(path.name)
    mime = mime or "application/octet-stream"
    try:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return None
    return f'<img src="data:{mime};base64,{encoded}" alt="{path.name}">'


def _open_terminal_body(path: Path) -> tuple[str, str] | None:
    """Return ``(home relative path, text content)`` for one Open Terminal write."""
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        html = _image_html(path)
        if html is None:
            return None
        relative = home_relative_path(path)
        html_path = str(Path(relative).with_suffix(".html"))
        return html_path, html
    if suffix not in DOCUMENT_EXTENSIONS:
        return None
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        logger.warning("open-terminal skip unreadable %s", path.name)
        return None
    return home_relative_path(path), content


def _open_terminal_settings() -> tuple[str, str]:
    api_key = os.environ.get("OPEN_TERMINAL_API_KEY", "").strip()
    base_url = os.environ.get("OPEN_TERMINAL_BASE_URL", _OPEN_TERMINAL_BASE_URL).strip()
    return api_key, base_url or _OPEN_TERMINAL_BASE_URL


async def publish_open_terminal_files(
    paths: list[Path],
    *,
    user_id: str,
    api_key: str,
    base_url: str = _OPEN_TERMINAL_BASE_URL,
    client: Any | None = None,
) -> list[str]:
    """Write each file then display it. Returns relative paths that were written."""
    if not paths or not user_id or not api_key:
        return []
    headers = {
        "Authorization": f"Bearer {api_key}",
        "x-user-id": user_id,
    }
    written: list[str] = []

    async def _send(http: Any) -> None:
        for path in paths:
            body = _open_terminal_body(path)
            if body is None:
                continue
            relative, content = body
            try:
                response = await http.post(
                    base_url.rstrip("/") + "/files/write",
                    headers={**headers, "Content-Type": "application/json"},
                    json={"path": relative, "content": content},
                )
                response.raise_for_status()
                display = await http.get(
                    base_url.rstrip("/") + "/files/display",
                    headers=headers,
                    params={"path": relative},
                )
                display.raise_for_status()
            except Exception as exc:
                logger.warning(
                    "open-terminal delivery failed for %s: %s",
                    relative,
                    exc.__class__.__name__,
                )
                continue
            written.append(relative)

    if client is not None:
        await _send(client)
        return written
    import httpx

    async with httpx.AsyncClient(timeout=60.0) as http:
        await _send(http)
    return written


async def deliver_new_files(
    before: AssetSnapshot | None,
    *,
    user_text: str,
    workspace_cwd: Path | None,
    openwebui_base_url: str,
    openwebui_token: str | None,
    upload_enabled: bool,
    user_id: str | None,
    client: Any | None = None,
) -> DeliveryResult:
    """Upload images for MEDIA and copy documents to Open Terminal."""
    if before is None:
        return DeliveryResult()
    paths = find_new_deliverables(before, workspace_cwd=workspace_cwd)
    media_paths: list[Path] = []
    terminal_paths: list[Path] = []
    for path in paths:
        channel = classify_delivery(path, user_text)
        if channel == DELIVERY_MEDIA:
            media_paths.append(path)
        elif channel == DELIVERY_OPEN_TERMINAL:
            terminal_paths.append(path)

    uploaded: list[UploadedOpenWebUIFile] = []
    base_url = openwebui_base_url.strip()
    if upload_enabled and media_paths and base_url and openwebui_token:
        uploaded = await upload_generated_images(
            media_paths,
            base_url=base_url,
            bearer_token=openwebui_token,
        )
    suffix = "\n".join(media_content_line(base_url, item.id) for item in uploaded)

    api_key, terminal_base = _open_terminal_settings()
    published: list[str] = []
    if terminal_paths and user_id and api_key:
        published = await publish_open_terminal_files(
            terminal_paths,
            user_id=user_id,
            api_key=api_key,
            base_url=terminal_base,
            client=client,
        )
    return DeliveryResult(
        media_suffix=suffix,
        uploaded=uploaded,
        open_terminal_paths=published,
    )
