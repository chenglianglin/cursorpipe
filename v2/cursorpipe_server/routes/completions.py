"""POST /v1/chat/completions — OpenAI-compatible chat completions.

Session routing
---------------
No session header              → stateless (one-shot per request)
Header present, known ID       → stateful (existing agent.send())
Header present, unknown ID     → stateful (create new agent, return ID in response header)

Accepted session headers, first match wins:
  X-Cursor-Session-ID, then OpenClaw's session_id, then x-session-affinity.

The first turn of a session receives the flattened transcript. Later turns send
the newest user question. A trailing OpenClaw runtime-context message is kept
with that question; it is not sent alone. The SDK Agent holds the earlier history.

Thinking / cursor_params
------------------------
Per-request cursor_params (via extra_body) take priority over the global
CURSORPIPE_THINKING_LEVEL. When either is active, thinking chunks arrive as
delta.reasoning_content (streaming) or cursor_metadata.thinking (non-streaming).
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from cursorpipe._client import (
    CompletionResult,
    StreamChunk,
    complete,
    complete_stateful,
    stream_complete,
    stream_complete_stateful,
)
from cursorpipe._config import settings
from cursorpipe._delivery import (
    deliver_new_files,
    join_media_suffix,
    open_terminal_user_id,
)
from cursorpipe._generated_assets import AssetSnapshot, snapshot_generated_assets
from cursorpipe_server.schemas import (
    ChatCompletionChunk,
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionUsage,
    CursorMetadata,
    CursorToolCall,
    DeltaMessage,
    OpenWebUIUploadedFile,
    StreamChoice,
)
from cursorpipe_server.usage import token_usage_to_openai

router = APIRouter()
logger = logging.getLogger("cursorpipe.completions")

SESSION_HEADER = "X-Cursor-Session-ID"
# OpenClaw sends these when compat.sendSessionAffinityHeaders is true.
# x-client-request-id is omitted: other clients use it as a per-request id.
AFFINITY_SESSION_HEADERS = ("session_id", "x-session-affinity")
USER_ID_HEADER = "X-User-Id"
EXPOSE_THINKING_HEADER = "X-Cursorpipe-Expose-Thinking"

# OpenClaw channel history envelope (see openclaw history.ts markers).
HISTORY_CONTEXT_MARKER = "[Chat messages since your last reply - for context]"
RECENT_HISTORY_CONTEXT_MARKER = "[Recent chat messages - for context]"
CURRENT_MESSAGE_MARKER = "[Current message - respond to this]"
OPENCLAW_INTERNAL_CONTEXT_BEGIN = "<<<BEGIN_OPENCLAW_INTERNAL_CONTEXT>>>"


def _incoming_session_id(request: Request) -> str:
    """Resolve the session id from cursorpipe or OpenClaw affinity headers."""
    explicit = request.headers.get(SESSION_HEADER, "").strip()
    if explicit:
        return explicit
    for name in AFFINITY_SESSION_HEADERS:
        value = request.headers.get(name, "").strip()
        if value:
            return value
    return ""


def _stateful_prompt(messages: list, *, initial: bool) -> str:
    """Seed a new agent with the transcript; later turns send the new question."""
    from cursorpipe._client import _flatten_messages, prepend_account_context

    if not initial:
        prompt = _followup_prompt(messages)
    else:
        prompt, _system = _flatten_messages(_messages_as_dicts(messages))
        prompt = prompt or _followup_prompt(messages)
        if _has_conversation_context_marker(prompt):
            prompt = _extract_active_user_instruction(prompt)
    return prepend_account_context(prompt, messages)


def _message_text(message) -> str:
    content = _message_content(message) or ""
    if isinstance(content, list):
        return " ".join(
            block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
        )
    return content


def _has_conversation_context_marker(text: str) -> bool:
    return (
        HISTORY_CONTEXT_MARKER in text
        or RECENT_HISTORY_CONTEXT_MARKER in text
        or CURRENT_MESSAGE_MARKER in text
    )


def _is_runtime_context(text: str) -> bool:
    """True when this user turn is only OpenClaw runtime/tenant injection, not the merchant question."""
    if not text or not text.strip():
        return False
    # Envelope turns carry the real question even when internal context is prepended in the same blob.
    if _has_conversation_context_marker(text):
        return False
    if OPENCLAW_INTERNAL_CONTEXT_BEGIN in text:
        return True
    if text.strip().startswith("Conversation info: ⟦openclaw:ctx⟧"):
        return True
    if "OpenClaw runtime context for the active user request" in text:
        return True
    if "OpenClaw runtime context for the immediately preceding user message" in text:
        return True
    if "OpenClaw runtime context (internal):" in text:
        return True
    return "OpenClaw runtime context:" in text


def _extract_active_user_instruction(text: str) -> str:
    """Prefer the Current message section over replayed chat history in one user turn."""
    if not text:
        return text
    normalized = text.replace("\r\n", "\n")
    if CURRENT_MESSAGE_MARKER not in normalized:
        return text.strip()
    after = normalized.split(CURRENT_MESSAGE_MARKER, 1)[1].strip()
    if after.startswith("User:"):
        after = after[5:].lstrip()
    elif after.startswith("User："):
        after = after[5:].lstrip()
    return after.strip() or text.strip()


def _message_content(message):
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", None)


def _user_messages(messages: list) -> list:
    selected = []
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        if role == "user":
            selected.append(message)
    return selected


def _current_user_message(messages: list):
    """The user turn this reply answers. Runtime-only carriers after it are not the question."""
    users = _user_messages(messages)
    if not users:
        return None
    last_real = None
    for index in range(len(users) - 1, -1, -1):
        if not _is_runtime_context(_message_text(users[index])):
            last_real = index
            break
    if last_real is None:
        return users[-1]
    return users[last_real]


def _current_turn_images(messages: list):
    from cursorpipe._client import sdk_images_from_content

    message = _current_user_message(messages)
    if message is None:
        return []
    return sdk_images_from_content(_message_content(message))


def _followup_prompt(messages: list) -> str:
    """Send the newest real user question, with any runtime context after it.

    The runtime-context carrier is itself role=user and is often last. Sending
    only that carrier drops the question for this turn, so the agent answers
    the previous one.
    """
    user_texts = [
        _message_text(message) for message in messages if message.role == "user"
    ]
    if not user_texts:
        return ""
    last_real = None
    for index in range(len(user_texts) - 1, -1, -1):
        if not _is_runtime_context(user_texts[index]):
            last_real = index
            break
    if last_real is None:
        return user_texts[-1]
    context = [
        text
        for text in user_texts[last_real + 1 :]
        if _is_runtime_context(text) and text.strip()
    ]
    question = _extract_active_user_instruction(user_texts[last_real])
    if not context:
        return question
    return "\n\n".join([*context, question])


def _log_stateful_routing_debug(
    session_id: str,
    x_user_id_raw: str | None,
    user_id_value: str,
) -> None:
    from cursorpipe._config import settings as app_settings

    if not app_settings.effective_log_request_headers:
        return
    if not logger.isEnabledFor(logging.INFO):
        return
    from cursorpipe._user_workspace import resolve_workspace_layout

    layout = resolve_workspace_layout(session_id, user_id_value)
    logger.info(
        "[stateful] session_id=%r  x_user_id_header=%r  resolved_user_id=%r  "
        "env_var=%s  agent_cwd=%s",
        session_id,
        x_user_id_raw,
        user_id_value,
        app_settings.session_user_id_env_var,
        layout.cwd,
    )


def _messages_as_dicts(messages: list) -> list[dict]:
    return [m.model_dump(exclude_none=True) for m in messages]


def _include_stream_usage(body: ChatCompletionRequest) -> bool:
    return bool(body.stream_options and body.stream_options.include_usage)


def _expose_thinking(request: Request) -> bool:
    return request.headers.get(EXPOSE_THINKING_HEADER, "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _openai_usage(result: CompletionResult) -> CompletionUsage | None:
    if result.usage is None:
        return None
    return token_usage_to_openai(result.usage)


def _cursor_metadata(
    result: CompletionResult,
    session_id: str | None = None,
    *,
    openwebui_files: list[OpenWebUIUploadedFile] | None = None,
) -> CursorMetadata:
    usage = result.usage
    return CursorMetadata(
        duration_ms=result.duration_ms,
        run_id=result.run_id,
        agent_id=result.agent_id,
        session_id=session_id,
        thinking=result.thinking,
        thinking_duration_ms=result.thinking_duration_ms,
        cache_read_tokens=usage.cache_read_tokens if usage else 0,
        cache_write_tokens=usage.cache_write_tokens if usage else 0,
        tools=[CursorToolCall(**item) for item in (result.tools or [])],
        openwebui_files=list(openwebui_files or ()),
    )


def _request_bearer_token(request: Request | None) -> str | None:
    if request is None:
        return None
    auth = request.headers.get("Authorization", "").strip()
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        return token or None
    return None


def _openwebui_upload_token(request: Request | None) -> str | None:
    override = settings.openwebui_api_key.strip()
    if override:
        return override
    return _request_bearer_token(request)


def _delivery_user_text(messages: list) -> str:
    message = _current_user_message(messages)
    if message is None:
        return ""
    return _extract_active_user_instruction(_message_text(message))


async def _finish_generated_delivery(
    before: AssetSnapshot | None,
    *,
    request: Request | None,
    workspace_cwd: Path | None,
    user_text: str,
    session_id: str,
) -> tuple[str, list[OpenWebUIUploadedFile]]:
    header = request.headers.get(USER_ID_HEADER) if request is not None else None
    result = await deliver_new_files(
        before,
        user_text=user_text,
        workspace_cwd=workspace_cwd,
        openwebui_base_url=settings.openwebui_base_url,
        openwebui_token=_openwebui_upload_token(request),
        upload_enabled=settings.openwebui_upload_generated_images,
        user_id=open_terminal_user_id(header, session_id),
    )
    uploaded = [
        OpenWebUIUploadedFile(
            id=item.id,
            filename=item.filename,
            local_path=item.local_path,
        )
        for item in result.uploaded
    ]
    return result.media_suffix, uploaded


def _asset_snapshot_for_request(
    *,
    workspace_cwd: Path | None,
) -> AssetSnapshot:
    return snapshot_generated_assets(workspace_cwd=workspace_cwd)


# ── Main endpoint ────────────────────────────────────────────────────────────


@router.post("/v1/chat/completions", tags=["completions"])
async def chat_completions(request: Request, body: ChatCompletionRequest):
    cursor_client = request.app.state.cursor_client
    session_store = request.app.state.session_store

    incoming_session_id = _incoming_session_id(request)
    is_stateful = bool(incoming_session_id)
    model = body.model or settings.model
    expose_thinking = _expose_thinking(request)

    if is_stateful:
        from cursorpipe._session_env import resolve_user_id_value

        x_user_id_raw = request.headers.get(USER_ID_HEADER)
        user_id_value = resolve_user_id_value(
            incoming_session_id,
            x_user_id_raw,
        )
        _log_stateful_routing_debug(
            incoming_session_id, x_user_id_raw, user_id_value
        )
        from cursorpipe._user_workspace import resolve_workspace_layout

        layout = resolve_workspace_layout(incoming_session_id, user_id_value)
        return await _handle_stateful(
            body=body,
            model=model,
            incoming_session_id=incoming_session_id,
            user_id_value=user_id_value,
            workspace_cwd=layout.cwd,
            cursor_client=cursor_client,
            session_store=session_store,
            expose_thinking=expose_thinking,
            request=request,
        )
    return await _handle_stateless(
        body=body,
        model=model,
        cursor_client=cursor_client,
        expose_thinking=expose_thinking,
        request=request,
    )


# ── Stateless ────────────────────────────────────────────────────────────────


async def _handle_stateless(
    body: ChatCompletionRequest,
    model: str,
    cursor_client,
    expose_thinking: bool,
    request: Request,
):
    messages = _messages_as_dicts(body.messages)
    images = _current_turn_images(messages)
    cursor_params = body.cursor_params or None
    asset_before = _asset_snapshot_for_request(workspace_cwd=None)
    user_text = _delivery_user_text(messages)
    session_id = _incoming_session_id(request)

    if body.stream:
        return EventSourceResponse(
            _stateless_stream_generator(
                messages,
                model,
                cursor_client,
                cursor_params,
                images=images,
                expose_thinking=expose_thinking,
                include_usage=_include_stream_usage(body),
                asset_before=asset_before,
                request=request,
                user_text=user_text,
                session_id=session_id,
            ),
            media_type="text/event-stream",
        )

    result = await complete(messages, model, cursor_client, cursor_params, images=images)
    media_suffix, owui_files = await _finish_generated_delivery(
        asset_before,
        request=request,
        workspace_cwd=None,
        user_text=user_text,
        session_id=session_id,
    )
    return JSONResponse(
        ChatCompletionResponse(
            model=result.actual_model or model,
            choices=[
                ChatCompletionChoice(
                    message=ChatCompletionMessage(
                        content=join_media_suffix(result.text, media_suffix),
                        reasoning_content=result.thinking or None,
                    ),
                    finish_reason=result.finish_reason,  # type: ignore[arg-type]
                )
            ],
            usage=_openai_usage(result),
            cursor_metadata=_cursor_metadata(result, openwebui_files=owui_files),
        ).model_dump(exclude_none=True)
    )


async def _stateless_stream_generator(
    messages: list[dict],
    model: str,
    cursor_client,
    cursor_params: dict[str, str] | None = None,
    images=None,
    *,
    expose_thinking: bool,
    include_usage: bool = False,
    asset_before: AssetSnapshot | None = None,
    request: Request | None = None,
    user_text: str = "",
    session_id: str = "",
):
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    pending_usage = None
    tool_calls: list[dict[str, str]] = []

    # Opening chunk with role
    yield {"data": ChatCompletionChunk(
        id=completion_id, created=created, model=model,
        choices=[StreamChoice(delta=DeltaMessage(role="assistant"))],
    ).model_dump_json(exclude_none=True)}

    async for chunk in stream_complete(
        messages,
        model,
        cursor_client,
        cursor_params,
        images=images,
        expose_thinking=expose_thinking,
    ):
        if chunk.type == "usage":
            pending_usage = chunk.usage
            continue
        if chunk.type == "tools":
            tool_calls = list(chunk.tools or [])
            continue
        yield {"data": _chunk_to_sse(chunk, completion_id, created, model)}

    media_suffix, owui_files = await _finish_generated_delivery(
        asset_before,
        request=request,
        workspace_cwd=None,
        user_text=user_text,
        session_id=session_id,
    )
    delivery_chunk = _delivery_stream_chunk(
        completion_id,
        created,
        model,
        media_suffix,
        owui_files,
    )
    if delivery_chunk is not None:
        yield {"data": delivery_chunk}

    # Final stop chunk
    yield {"data": ChatCompletionChunk(
        id=completion_id, created=created, model=model,
        choices=[StreamChoice(delta=DeltaMessage(), finish_reason="stop")],
        cursor_metadata=CursorMetadata(
            session_id=session_id or None,
            tools=[CursorToolCall(**item) for item in tool_calls],
        ) if tool_calls else None,
    ).model_dump_json(exclude_none=True)}

    if include_usage and pending_usage is not None:
        yield {"data": ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=model,
            choices=[],
            usage=token_usage_to_openai(pending_usage),
        ).model_dump_json(exclude_none=True)}

    yield {"data": "[DONE]"}


# ── Stateful ─────────────────────────────────────────────────────────────────


async def _handle_stateful(
    body: ChatCompletionRequest,
    model: str,
    incoming_session_id: str,
    user_id_value: str,
    workspace_cwd: Path,
    cursor_client,
    session_store,
    expose_thinking: bool,
    request: Request,
):
    cursor_params = body.cursor_params or None

    from cursorpipe._config import settings as app_settings
    from cursorpipe._session_env import session_env_vars, write_session_env_file

    if app_settings.session_user_id_env:
        write_session_env_file(
            app_settings.workspace,
            incoming_session_id,
            session_env_vars(user_id_value),
        )

    entry = await session_store.get(incoming_session_id)
    if entry is None:
        entry = await session_store.get_or_create(
            incoming_session_id,
            model,
            cursor_client,
            cursor_params,
            user_id_value=user_id_value,
        )

    response_headers = {SESSION_HEADER: entry.session_id}
    prompt = _stateful_prompt(
        body.messages,
        initial=await session_store.consume_initial_prompt(entry.session_id),
    )
    images = _current_turn_images(body.messages)
    asset_before = _asset_snapshot_for_request(workspace_cwd=workspace_cwd)
    user_text = _delivery_user_text(body.messages)

    if body.stream:
        return EventSourceResponse(
            _stateful_stream_generator(
                entry,
                prompt,
                model,
                images=images,
                expose_thinking=expose_thinking,
                include_usage=_include_stream_usage(body),
                asset_before=asset_before,
                request=request,
                workspace_cwd=workspace_cwd,
                user_text=user_text,
                session_id=incoming_session_id,
            ),
            media_type="text/event-stream",
            headers=response_headers,
        )

    result = await complete_stateful(entry, prompt, images=images)
    media_suffix, owui_files = await _finish_generated_delivery(
        asset_before,
        request=request,
        workspace_cwd=workspace_cwd,
        user_text=user_text,
        session_id=incoming_session_id,
    )
    return JSONResponse(
        content=ChatCompletionResponse(
            model=result.actual_model or model,
            choices=[
                ChatCompletionChoice(
                    message=ChatCompletionMessage(
                        content=join_media_suffix(result.text, media_suffix),
                        reasoning_content=result.thinking or None,
                    ),
                    finish_reason=result.finish_reason,  # type: ignore[arg-type]
                )
            ],
            usage=_openai_usage(result),
            cursor_metadata=_cursor_metadata(
                result,
                session_id=entry.session_id,
                openwebui_files=owui_files,
            ),
        ).model_dump(exclude_none=True),
        headers=response_headers,
    )


async def _stateful_stream_generator(
    entry,
    last_user_message: str,
    model: str,
    images=None,
    *,
    expose_thinking: bool,
    include_usage: bool = False,
    asset_before: AssetSnapshot | None = None,
    request: Request | None = None,
    workspace_cwd: Path | None = None,
    user_text: str = "",
    session_id: str = "",
):
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    pending_usage = None
    tool_calls: list[dict[str, str]] = []

    yield {"data": ChatCompletionChunk(
        id=completion_id, created=created, model=model,
        choices=[StreamChoice(delta=DeltaMessage(role="assistant"))],
    ).model_dump_json(exclude_none=True)}

    async for chunk in stream_complete_stateful(
        entry,
        last_user_message,
        images=images,
        expose_thinking=expose_thinking,
    ):
        if chunk.type == "usage":
            pending_usage = chunk.usage
            continue
        if chunk.type == "tools":
            tool_calls = list(chunk.tools or [])
            continue
        yield {"data": _chunk_to_sse(chunk, completion_id, created, model)}

    media_suffix, owui_files = await _finish_generated_delivery(
        asset_before,
        request=request,
        workspace_cwd=workspace_cwd,
        user_text=user_text,
        session_id=session_id,
    )
    delivery_chunk = _delivery_stream_chunk(
        completion_id,
        created,
        model,
        media_suffix,
        owui_files,
        session_id=entry.session_id,
    )
    if delivery_chunk is not None:
        yield {"data": delivery_chunk}

    yield {"data": ChatCompletionChunk(
        id=completion_id, created=created, model=model,
        choices=[StreamChoice(delta=DeltaMessage(), finish_reason="stop")],
        cursor_metadata=CursorMetadata(
            session_id=entry.session_id,
            tools=[CursorToolCall(**item) for item in tool_calls],
        ) if tool_calls else None,
    ).model_dump_json(exclude_none=True)}

    if include_usage and pending_usage is not None:
        yield {"data": ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=model,
            choices=[],
            usage=token_usage_to_openai(pending_usage),
        ).model_dump_json(exclude_none=True)}

    yield {"data": "[DONE]"}


# ── Helpers ───────────────────────────────────────────────────────────────────


def _delivery_stream_chunk(
    completion_id: str,
    created: int,
    model: str,
    media_suffix: str,
    owui_files: list[OpenWebUIUploadedFile],
    session_id: str | None = None,
) -> str | None:
    if not media_suffix and not owui_files:
        return None
    metadata = None
    if owui_files:
        metadata = CursorMetadata(session_id=session_id, openwebui_files=owui_files)
    return ChatCompletionChunk(
        id=completion_id,
        created=created,
        model=model,
        choices=[StreamChoice(delta=DeltaMessage(content=media_suffix or None))],
        cursor_metadata=metadata,
    ).model_dump_json(exclude_none=True)


def _chunk_to_sse(chunk: StreamChunk, completion_id: str, created: int, model: str) -> str:
    """Convert a StreamChunk to an SSE data payload string."""
    if chunk.type == "thinking":
        delta = DeltaMessage(reasoning_content=chunk.text)
    else:
        delta = DeltaMessage(content=chunk.text)

    return ChatCompletionChunk(
        id=completion_id,
        created=created,
        model=model,
        choices=[StreamChoice(delta=delta)],
    ).model_dump_json(exclude_none=True)
