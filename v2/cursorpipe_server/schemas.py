"""OpenAI-compatible request and response Pydantic models."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ── Request ─────────────────────────────────────────────────────────────────────

_ROLE_ALIASES: dict[str, Literal["system", "user", "assistant", "tool"]] = {
    "developer": "system",
    "function": "tool",
    "toolresult": "tool",
    "tool_result": "tool",
}

# Exposed via /health so operators can confirm a running instance has role normalization.
MESSAGE_ROLE_ALIASES = tuple(sorted(_ROLE_ALIASES))


def normalize_chat_message_role(role: object) -> object:
    """Map OpenAI-compatible alias roles before strict validation.

    GPT-5 / OpenClaw often send ``developer`` instead of ``system``.
    Legacy clients may send ``function`` instead of ``tool``.
    Pi-style transcripts may use ``toolResult`` (camelCase).
    """
    if isinstance(role, list):
        role = role[0] if role else None
    if role is None or role == "":
        return "user"
    if not isinstance(role, str):
        return role
    stripped = role.strip()
    normalized = stripped.lower()
    mapped = _ROLE_ALIASES.get(normalized)
    if mapped is not None:
        return mapped
    # camelCase toolResult → toolresult after lower(); handle explicit camelCase too.
    if stripped == "toolResult":
        return "tool"
    return stripped


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"] = "user"
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, role: object) -> object:
        return normalize_chat_message_role(role)


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    # Accept and silently ignore unknown OpenAI fields (logit_bias, top_p,
    # frequency_penalty, etc.) so clients never get 422s for fields we
    # don't implement.
    model_config = ConfigDict(extra="ignore")

    model: str = Field(default="composer-2.5")
    messages: list[ChatMessage] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _normalize_messages_roles(cls, data: Any) -> Any:
        """Normalize roles on raw JSON before nested ChatMessage validation."""
        if not isinstance(data, dict):
            return data
        raw_messages = data.get("messages")
        if not isinstance(raw_messages, list):
            return data
        normalized_messages: list[Any] = []
        for item in raw_messages:
            if isinstance(item, dict):
                msg = dict(item)
                if "role" in msg:
                    msg["role"] = normalize_chat_message_role(msg["role"])
                normalized_messages.append(msg)
            else:
                normalized_messages.append(item)
        return {**data, "messages": normalized_messages}
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    # cursorpipe extension: per-request Cursor SDK model parameters.
    # Pass via OpenAI SDK as extra_body={"cursor_params": {"reasoning": "medium"}}.
    # Keys/values must match those listed in GET /v1/models → cursor_parameters.
    # Takes priority over the global CURSORPIPE_THINKING_LEVEL setting.
    cursor_params: dict[str, str] | None = None


# ── Non-streaming response ───────────────────────────────────────────────────────


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str
    reasoning_content: str | None = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: Literal["stop", "length"] = "stop"


class OpenWebUIUploadedFile(BaseModel):
    """Open WebUI ``/api/v1/files`` record after post-generation upload."""

    id: str
    filename: str = ""
    local_path: str = ""


class CursorToolCall(BaseModel):
    """One tool call from the Cursor run. Target is a short path or command, not the script."""

    call_id: str = ""
    name: str = ""
    status: str = ""
    target: str = ""


class CursorMetadata(BaseModel):
    duration_ms: int = 0
    run_id: str | None = None
    agent_id: str | None = None
    session_id: str | None = None
    thinking: str | None = None
    thinking_duration_ms: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    tools: list[CursorToolCall] = Field(default_factory=list)
    openwebui_files: list[OpenWebUIUploadedFile] = Field(default_factory=list)


class CompletionTokensDetails(BaseModel):
    reasoning_tokens: int | None = None


class PromptTokensDetails(BaseModel):
    cached_tokens: int | None = None


class CompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    completion_tokens_details: CompletionTokensDetails | None = None
    prompt_tokens_details: PromptTokensDetails | None = None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: CompletionUsage | None = None
    cursor_metadata: CursorMetadata = Field(default_factory=CursorMetadata)


# ── Streaming response (SSE chunks) ─────────────────────────────────────────────


class DeltaMessage(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None
    reasoning_content: str | None = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: Literal["stop", "length"] | None = None


class ChatCompletionChunk(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[StreamChoice]
    usage: CompletionUsage | None = None
    cursor_metadata: CursorMetadata | None = None


# ── Models endpoint ──────────────────────────────────────────────────────────────


class ModelParamValueDef(BaseModel):
    """One accepted value for a model parameter (e.g. value="high")."""

    value: str
    display_name: str = ""


class ModelParamDef(BaseModel):
    """A per-model parameter definition exposed by the Cursor SDK (e.g. thinking)."""

    id: str
    display_name: str = ""
    values: list[ModelParamValueDef] = Field(default_factory=list)


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "cursor"
    # cursorpipe extension: per-model parameters from the SDK (e.g. thinking=low|high).
    # Standard OpenAI clients will ignore this field.
    cursor_parameters: list[ModelParamDef] = Field(default_factory=list)


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


# ── Sessions endpoint ────────────────────────────────────────────────────────────


class SessionInfo(BaseModel):
    id: str
    model: str
    created_at: str
    last_used_at: str


class SessionList(BaseModel):
    object: Literal["list"] = "list"
    data: list[SessionInfo]


class CreateSessionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = Field(default="composer-2.5")
    # cursorpipe extension: Cursor SDK model parameters to apply for this session.
    cursor_params: dict[str, str] | None = None
