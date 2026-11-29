"""Record tool calls for one Cursor run without keeping secrets or full scripts."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

logger = logging.getLogger("cursorpipe.tools")

_SECRET = re.compile(
    r"(?i)(access_token|api[_-]?key|authorization|bearer|token)\s*[=:]\s*\S+"
)
_TARGET_KEYS = ("command", "path", "file_path", "filePath", "target", "url")


@dataclass
class ToolTrace:
    call_id: str
    name: str
    status: str
    target: str

    def as_dict(self) -> dict[str, str]:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "status": self.status,
            "target": self.target,
        }


@dataclass
class ToolLedger:
    _items: dict[str, ToolTrace] = field(default_factory=dict)
    _order: list[str] = field(default_factory=list)
    _anon: int = 0

    def note(self, call_id: str, name: str, status: str, target: str) -> None:
        key = call_id.strip() or f"anon-{self._anon}"
        if not call_id.strip():
            self._anon += 1
        existing = self._items.get(key)
        if existing is None:
            trace = ToolTrace(key, name or "unknown", status or "running", target)
            self._order.append(key)
            self._items[key] = trace
            if trace.status in {"completed", "error"}:
                logger.info(
                    "[TOOL] done name=%s status=%s target=%s",
                    trace.name,
                    trace.status,
                    trace.target or "-",
                )
            else:
                logger.info("[TOOL] start name=%s target=%s", trace.name, trace.target or "-")
            return
        if name and existing.name == "unknown":
            existing.name = name
        if target and not existing.target:
            existing.target = target
        if status:
            existing.status = status
        if status in {"completed", "error"}:
            logger.info(
                "[TOOL] done name=%s status=%s target=%s",
                existing.name,
                existing.status,
                existing.target or "-",
            )

    def as_list(self) -> list[dict[str, str]]:
        return [self._items[key].as_dict() for key in self._order]


def clip_target(value: str) -> str:
    text = " ".join(value.split())
    text = _SECRET.sub(r"\1=<redacted>", text)
    if len(text) > 120:
        return text[:117] + "..."
    return text


def label_tool_call(tool_call: object) -> tuple[str, str]:
    """Return a short name and target. Args that are not a path or command are dropped."""
    if not isinstance(tool_call, Mapping):
        return "unknown", ""
    name = str(tool_call.get("name") or tool_call.get("toolName") or "")
    args = tool_call.get("args") or tool_call.get("parameters") or tool_call.get("params")
    if not name:
        for key, value in tool_call.items():
            if not isinstance(value, Mapping):
                continue
            name = str(key)
            for suffix in ("ToolCall", "Call"):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
                    break
            args = value.get("args") or value.get("parameters") or value
            break
    target = ""
    if isinstance(args, Mapping):
        for key in _TARGET_KEYS:
            raw = args.get(key)
            if isinstance(raw, str) and raw.strip():
                target = clip_target(raw)
                break
    return name or "unknown", target


def note_tool_message(ledger: ToolLedger, message: object) -> None:
    if getattr(message, "type", None) != "tool_call":
        return
    name = str(getattr(message, "name", "") or "")
    status = str(getattr(message, "status", "") or "")
    target = ""
    args = getattr(message, "args", None)
    if isinstance(args, Mapping):
        _, target = label_tool_call({"name": name, "args": args})
    ledger.note(str(getattr(message, "call_id", "") or ""), name, status, target)


def note_interaction(ledger: ToolLedger, update: object) -> None:
    update_type = getattr(update, "type", None)
    if update_type not in {"tool-call-started", "tool-call-completed"}:
        return
    name, target = label_tool_call(getattr(update, "tool_call", None))
    status = "running" if update_type == "tool-call-started" else "completed"
    ledger.note(str(getattr(update, "call_id", "") or ""), name, status, target)
