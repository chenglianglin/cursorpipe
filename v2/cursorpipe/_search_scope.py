"""Keep installed libraries out of the Cursor bridge search scope.

The bridge workspace is the OpenClaw state directory, so Grep and Glob start
there. Installed npm and Python libraries are not source. Writing the same
patterns to ``.cursorignore`` is what the SDK consults for that workspace.
"""

from __future__ import annotations

from pathlib import Path

MARKER = "# cursorpipe: installed libraries are outside the search scope"
LIBRARY_IGNORE_PATTERNS = (
    "npm/",
    "node_modules/",
    "extensions/**/node_modules/",
    "plugins/**/node_modules/",
    "**/.venv/",
    "**/site-packages/",
    "**/dist-packages/",
    "**/__pycache__/",
)


def ensure_library_search_excludes(workspace: Path) -> list[str]:
    """Append missing library excludes to ``workspace/.cursorignore``.

    Returns the patterns that were added. Existing lines are left in place.
    """
    path = workspace / ".cursorignore"
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    present = {line.strip() for line in existing.splitlines()}
    missing = [pattern for pattern in LIBRARY_IGNORE_PATTERNS if pattern not in present]
    if not missing:
        return []
    prefix = ""
    if existing and not existing.endswith("\n"):
        prefix = "\n"
    block = [MARKER] if MARKER not in present else []
    block.extend(missing)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(prefix + "\n".join(block) + "\n")
    return missing
