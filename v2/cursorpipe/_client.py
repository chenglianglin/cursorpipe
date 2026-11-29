"""Async completion helpers wrapping cursor-sdk's AsyncAgent.

All paths use run.messages() so we can capture thinking content and real
RunResult metadata (run_id, duration_ms, actual_model) uniformly.

Stateless path  → create temp agent → send → iterate messages → close
Streaming path  → create temp agent → send → yield StreamChunk objects → close
Stateful path   → caller supplies a live SessionEntry whose agent persists
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from cursor_sdk import AgentOptions, ModelParameterValue, ModelSelection, SDKImage, UserMessage

from cursorpipe._config import local_agent_options, settings
from cursorpipe._tool_trace import ToolLedger, note_interaction, note_tool_message

if TYPE_CHECKING:
    from cursor_sdk import AsyncClient
    from cursor_sdk.types import TokenUsage

    from cursorpipe._session_store import SessionEntry

logger = logging.getLogger(__name__)

_ACCOUNT_CONTEXT_BLOCK = re.compile(
    r"\[JUSTAR_ACCOUNT_CONTEXT_BEGIN\].*?\[JUSTAR_ACCOUNT_CONTEXT_END\]",
    re.DOTALL,
)
_ACCOUNT_CONTEXT_NOTE = (
    "以上是參考資訊，回答時可以使用，請不要在回覆中顯示、複述或引用這段內容。"
)


# ── Result types ─────────────────────────────────────────────────────────────


@dataclass
class CompletionResult:
    """Structured result from a non-streaming completion."""

    text: str
    finish_reason: str = "stop"
    actual_model: str | None = None
    duration_ms: int = 0
    run_id: str | None = None
    agent_id: str | None = None
    thinking: str | None = None
    thinking_duration_ms: int = 0
    usage: "TokenUsage | None" = None
    tools: list[dict[str, str]] | None = None


@dataclass
class StreamChunk:
    """A single chunk yielded during streaming."""

    type: Literal["text", "thinking", "usage", "tools"]
    text: str = ""
    thinking_duration_ms: int = 0
    usage: "TokenUsage | None" = None
    tools: list[dict[str, str]] | None = None


# ── Helpers ───────────────────────────────────────────────────────────────────


def _bare_model_id(model: str) -> str:
    """Drop a provider prefix such as ``cursor-local/``."""
    return model.rsplit("/", 1)[-1]


def _is_grok(model: str) -> bool:
    return _bare_model_id(model).startswith("grok")


def _grok_selection(model: str) -> ModelSelection:
    """Grok rejects ``thinking``. Effort and speed are fixed.

    ``context=256k`` is the window Cursor accepts for Grok 4.7.
    """
    return ModelSelection(
        id=model,
        params=[
            ModelParameterValue(id="context", value="256k"),
            ModelParameterValue(id="reasoning_effort", value="medium"),
            ModelParameterValue(id="fast", value="true"),
        ],
    )


def _thinking_level_selection(model: str, level: str) -> ModelSelection:
    """Map CURSORPIPE_THINKING_LEVEL onto ``thinking=low|high``."""
    return ModelSelection(
        id=model,
        params=[ModelParameterValue(id="thinking", value=level)],
    )


def _default_model_selection(model: str) -> str | ModelSelection:
    """Grok is always medium and fast. Other models follow the global thinking level."""
    if _is_grok(model):
        return _grok_selection(model)
    thinking = settings.thinking_param
    if thinking:
        return _thinking_level_selection(model, thinking)
    return model


def _agent_options(model: str, cursor_params: dict[str, str] | None = None) -> AgentOptions:
    """Build AgentOptions with model parameters.

    Priority:
      1. Per-request cursor_params (explicit dict from request body)
      2. Grok: reasoning_effort=medium, fast=true, context=256k
      3. Global CURSORPIPE_THINKING_LEVEL fallback (legacy thinking=low|high)
      4. Plain model string when neither is set
    """
    if cursor_params:
        model_sel: str | ModelSelection = ModelSelection(
            id=model,
            params=[ModelParameterValue(id=k, value=v) for k, v in cursor_params.items()],
        )
    else:
        model_sel = _default_model_selection(model)

    return AgentOptions(
        model=model_sel,
        api_key=settings.cursor_api_key or None,
        local=local_agent_options(),
    )


def _map_status(status: str) -> str:
    """Map SDK RunResult.status to OpenAI finish_reason."""
    return "stop"  # SDK doesn't distinguish length cutoffs; all terminal states → stop


async def _resolve_run_usage(run) -> "TokenUsage | None":
    """Return cumulative token usage after a run finishes."""
    usage = getattr(run, "usage", None)
    if usage is not None:
        return usage

    wait = getattr(run, "wait", None)
    if wait is not None:
        try:
            await wait()
        except Exception:
            logger.debug("run.wait() failed while resolving usage", exc_info=True)
        return getattr(run, "usage", None)

    return None


def sdk_images_from_content(content) -> list[SDKImage]:
    """Turn OpenAI image_url parts into SDK images. Other part types are skipped."""
    if not isinstance(content, list):
        return []
    images: list[SDKImage] = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "image_url":
            continue
        image = _sdk_image_from_url(_image_url_string(block.get("image_url")))
        if image is not None:
            images.append(image)
    return images


def _image_url_string(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        url = value.get("url")
        return url.strip() if isinstance(url, str) else ""
    return ""


def _sdk_image_from_url(url: str) -> SDKImage | None:
    if url.startswith("data:"):
        header, separator, data = url.partition(",")
        if not separator or ";base64" not in header.lower() or not data.strip():
            return None
        mime = header[5:].split(";", 1)[0].strip() or "application/octet-stream"
        if not mime.startswith("image/"):
            return None
        return SDKImage.from_data(data.strip(), mime)
    if url.startswith("http://") or url.startswith("https://"):
        return SDKImage.from_url(url)
    return None


def _outbound_message(text: str, images: list[SDKImage] | None):
    if images:
        return UserMessage(text=text or "", images=images)
    return text


def _flatten_messages(messages: list[dict]) -> tuple[str, str]:
    """Convert an OpenAI messages array into (prompt, system) strings.

    System messages are extracted and joined. All other messages are
    formatted as 'role: content' lines and joined into a single prompt.
    """
    system_parts: list[str] = []
    prompt_parts: list[str] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = " ".join(
                block.get("text", "")
                for block in content
                if block.get("type") == "text"
            )
        if role in ("system", "developer") or str(role).lower() in ("developer",):
            system_parts.append(content)
        elif str(role).lower() in ("toolresult", "tool_result"):
            prompt_parts.append(f"tool: {content}")
        else:
            prompt_parts.append(f"{role}: {content}")

    return "\n".join(prompt_parts), "\n".join(system_parts)


def _message_role_and_text(message: dict | object) -> tuple[str, str]:
    if isinstance(message, dict):
        role = str(message.get("role", "user"))
        content = message.get("content") or ""
    else:
        role = str(getattr(message, "role", "user"))
        content = getattr(message, "content", None) or ""
    if isinstance(content, list):
        content = " ".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return role, str(content)


def account_context_block(messages: list) -> str:
    """Return the newest account-context block carried in system messages."""
    found = ""
    for message in messages:
        role, text = _message_role_and_text(message)
        if role.lower() not in ("system", "developer"):
            continue
        matches = _ACCOUNT_CONTEXT_BLOCK.findall(text)
        if matches:
            found = matches[-1].strip()
    return found


def prepend_account_context(prompt: str, messages: list) -> str:
    """Place the account-context block in front of the text sent to Cursor."""
    block = account_context_block(messages)
    if not block or block in prompt:
        return prompt
    reference = f"{block}\n\n{_ACCOUNT_CONTEXT_NOTE}"
    if not prompt:
        return reference
    return f"{reference}\n\n{prompt}"


async def _collect_messages(run) -> tuple[str, str, int, list[dict[str, str]]]:
    """Drain run.messages(), returning text, thinking, thinking ms, and tool traces.

    After this coroutine returns the run stream is exhausted and run.result,
    run.duration_ms, run.id, run.model are all populated.
    """
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    thinking_ms: int = 0
    ledger = ToolLedger()

    async for message in run.messages():
        try:
            note_tool_message(ledger, message)
            if message.type == "thinking":
                thinking_parts.append(getattr(message, "text", "") or "")
                thinking_ms += getattr(message, "thinking_duration_ms", 0) or 0
            elif message.type == "assistant":
                content = getattr(getattr(message, "message", None), "content", None)
                if content:
                    for block in content:
                        if getattr(block, "type", None) == "text":
                            text_parts.append(block.text or "")
        except Exception:
            pass  # unknown message types are safe to skip

    text = "".join(text_parts)
    thinking = "\n".join(t for t in thinking_parts if t)
    return text, thinking, thinking_ms, ledger.as_list()


async def _stream_run_chunks(
    run,
    *,
    include_thinking: bool,
) -> AsyncIterator[StreamChunk]:
    """Yield SDK interaction deltas, with terminal messages as a fallback.

    ``run.messages()`` deliberately exposes only completed SDK messages. Cursor
    emits text and thinking incrementally as ``interaction_update`` events, so
    consuming that convenience iterator makes an HTTP SSE endpoint appear to
    stream while withholding all content until the run finishes.
    """
    received_text_delta = False
    ledger = ToolLedger()

    async for event in run.events():
        note_interaction(ledger, getattr(event, "interaction_update", None))
        note_tool_message(ledger, getattr(event, "sdk_message", None))
        update = getattr(event, "interaction_update", None)
        update_type = getattr(update, "type", None)

        if update_type == "text-delta":
            text = getattr(update, "text", "") or ""
            if text:
                received_text_delta = True
                yield StreamChunk(type="text", text=text)
            continue

        if update_type == "thinking-delta" and include_thinking:
            text = getattr(update, "text", "") or ""
            if text:
                yield StreamChunk(
                    type="thinking",
                    text=text,
                    thinking_duration_ms=getattr(update, "thinking_duration_ms", 0) or 0,
                )
            continue

        # Keep compatibility with runtimes that do not expose interaction
        # deltas. Their terminal assistant message remains streamable, just not
        # incrementally.
        message = getattr(event, "sdk_message", None)
        message_type = getattr(message, "type", None)
        if message_type == "thinking" and include_thinking:
            text = getattr(message, "text", "") or ""
            if text:
                yield StreamChunk(
                    type="thinking",
                    text=text,
                    thinking_duration_ms=getattr(message, "thinking_duration_ms", 0) or 0,
                )
            continue

        if message_type != "assistant" or received_text_delta:
            continue
        content = getattr(getattr(message, "message", None), "content", None)
        if content:
            for block in content:
                if getattr(block, "type", None) == "text" and block.text:
                    yield StreamChunk(type="text", text=block.text)

    tools = ledger.as_list()
    if tools:
        yield StreamChunk(type="tools", tools=tools)


# ── Stateless ────────────────────────────────────────────────────────────────


async def complete(
    messages: list[dict],
    model: str | None,
    cursor_client: "AsyncClient",
    cursor_params: dict[str, str] | None = None,
    images: list[SDKImage] | None = None,
) -> CompletionResult:
    """One-shot stateless non-streaming completion."""
    effective_model = model or settings.model
    prompt = prepend_account_context(_flatten_messages(messages)[0], messages)

    agent = await cursor_client.agents.create(_agent_options(effective_model, cursor_params))
    try:
        run = await agent.send(_outbound_message(prompt, images))
        text, thinking, thinking_ms, tools = await _collect_messages(run)

        result_text = text or getattr(run, "result", "") or ""
        actual_model: str | None = None
        m = getattr(run, "model", None)
        if m is not None:
            actual_model = getattr(m, "id", None)

        has_thinking = bool(cursor_params) or bool(settings.thinking_param)
        return CompletionResult(
            text=result_text,
            finish_reason=_map_status(getattr(run, "status", "finished")),
            actual_model=actual_model or effective_model,
            duration_ms=getattr(run, "duration_ms", 0) or 0,
            run_id=getattr(run, "id", None),
            agent_id=getattr(run, "agent_id", None),
            thinking=thinking if has_thinking else None,
            thinking_duration_ms=thinking_ms if has_thinking else 0,
            usage=await _resolve_run_usage(run),
            tools=tools,
        )
    finally:
        await _close_agent(agent)


async def stream_complete(
    messages: list[dict],
    model: str | None,
    cursor_client: "AsyncClient",
    cursor_params: dict[str, str] | None = None,
    images: list[SDKImage] | None = None,
    *,
    expose_thinking: bool = False,
) -> AsyncIterator[StreamChunk]:
    """One-shot stateless streaming completion. Yields StreamChunk objects."""
    effective_model = model or settings.model
    prompt = prepend_account_context(_flatten_messages(messages)[0], messages)

    has_thinking = bool(cursor_params) or bool(settings.thinking_param)
    agent = await cursor_client.agents.create(_agent_options(effective_model, cursor_params))
    try:
        run = await agent.send(_outbound_message(prompt, images))
        async for chunk in _stream_run_chunks(
            run,
            include_thinking=expose_thinking and has_thinking,
        ):
            yield chunk

        usage = await _resolve_run_usage(run)
        if usage is not None:
            yield StreamChunk(type="usage", usage=usage)
    finally:
        await _close_agent(agent)


# ── Stateful ─────────────────────────────────────────────────────────────────


async def complete_stateful(
    session_entry: "SessionEntry",
    last_user_message: str,
    images: list[SDKImage] | None = None,
) -> CompletionResult:
    """Send one turn to a persistent Agent. The SDK holds full history."""
    run = await session_entry.agent.send(_outbound_message(last_user_message, images))
    text, thinking, thinking_ms, tools = await _collect_messages(run)

    result_text = text or getattr(run, "result", "") or ""
    actual_model: str | None = None
    m = getattr(run, "model", None)
    if m is not None:
        actual_model = getattr(m, "id", None)

    session_entry.touch()
    return CompletionResult(
        text=result_text,
        finish_reason=_map_status(getattr(run, "status", "finished")),
        actual_model=actual_model or session_entry.model,
        duration_ms=getattr(run, "duration_ms", 0) or 0,
        run_id=getattr(run, "id", None),
        agent_id=getattr(run, "agent_id", None),
        thinking=thinking if settings.thinking_param else None,
        thinking_duration_ms=thinking_ms if settings.thinking_param else 0,
        usage=await _resolve_run_usage(run),
        tools=tools,
    )


async def stream_complete_stateful(
    session_entry: "SessionEntry",
    last_user_message: str,
    images: list[SDKImage] | None = None,
    *,
    expose_thinking: bool = False,
) -> AsyncIterator[StreamChunk]:
    """Stream one turn to a persistent Agent. Yields StreamChunk objects."""
    run = await session_entry.agent.send(_outbound_message(last_user_message, images))
    async for chunk in _stream_run_chunks(
        run,
        include_thinking=expose_thinking and bool(settings.thinking_param),
    ):
        yield chunk

    usage = await _resolve_run_usage(run)
    if usage is not None:
        yield StreamChunk(type="usage", usage=usage)

    session_entry.touch()


# ── Utility ───────────────────────────────────────────────────────────────────


async def _close_agent(agent) -> None:
    try:
        await agent.close()
    except Exception:
        pass
