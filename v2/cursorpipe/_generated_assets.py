"""Detect newly written image files from Cursor agent runs (e.g. GenerateImage)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
DOCUMENT_EXTENSIONS = frozenset({".html", ".htm", ".md", ".csv"})
DELIVERABLE_EXTENSIONS = IMAGE_EXTENSIONS | DOCUMENT_EXTENSIONS


def _file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@dataclass
class AssetSnapshot:
    """Image paths and signatures captured before a completion."""

    signatures: dict[str, tuple[int, int]] = field(default_factory=dict)


def asset_scan_roots(
    *,
    workspace_cwd: Path | None = None,
) -> list[Path]:
    """Directories to scan for generated images."""
    roots: list[Path] = []
    home_projects = Path.home() / ".cursor" / "projects"
    if home_projects.is_dir():
        roots.append(home_projects)
    from cursorpipe._config import settings

    ws = Path(settings.workspace).expanduser().resolve()
    for base in (ws, workspace_cwd):
        if base is None or not base.is_dir():
            continue
        for name in ("assets", "output", "reports"):
            candidate = base / name
            if candidate.is_dir():
                roots.append(candidate)
    return roots


def _iter_files_under(root: Path, extensions: frozenset[str]) -> list[Path]:
    found: list[Path] = []
    if root.name == "projects" and root.parent.name == ".cursor":
        allowed = extensions & IMAGE_EXTENSIONS
        if not allowed:
            return found
        for assets_dir in root.glob("*/assets"):
            if not assets_dir.is_dir():
                continue
            for entry in assets_dir.iterdir():
                if entry.is_file() and entry.suffix.lower() in allowed:
                    found.append(entry.resolve())
        return found
    if not root.is_dir():
        return found
    # Shallow scan for workspace assets/output/reports; bounded depth for safety
    for dirpath, dirnames, filenames in os.walk(root):
        depth = Path(dirpath).relative_to(root).parts
        if len(depth) > 4:
            dirnames.clear()
            continue
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() in extensions and path.is_file():
                found.append(path.resolve())
    return found


def _iter_image_files_under(root: Path) -> list[Path]:
    return _iter_files_under(root, IMAGE_EXTENSIONS)


def _iter_deliverable_files_under(root: Path) -> list[Path]:
    return _iter_files_under(root, DELIVERABLE_EXTENSIONS)


def snapshot_generated_assets(
    *,
    workspace_cwd: Path | None = None,
) -> AssetSnapshot:
    """Record image files present before a completion."""
    sigs: dict[str, tuple[int, int]] = {}
    for root in asset_scan_roots(workspace_cwd=workspace_cwd):
        for path in _iter_deliverable_files_under(root):
            try:
                sigs[str(path)] = _file_signature(path)
            except OSError:
                continue
    return AssetSnapshot(signatures=sigs)


def _find_new_files(
    before: AssetSnapshot,
    *,
    workspace_cwd: Path | None,
    extensions: frozenset[str],
) -> list[Path]:
    new_files: list[Path] = []
    for root in asset_scan_roots(workspace_cwd=workspace_cwd):
        for path in _iter_files_under(root, extensions):
            key = str(path)
            try:
                sig = _file_signature(path)
            except OSError:
                continue
            prev = before.signatures.get(key)
            if prev is None or sig[0] > prev[0] or sig[1] != prev[1]:
                new_files.append(path)
    seen: set[str] = set()
    ordered: list[Path] = []
    for path in sorted(new_files, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(path)
    return ordered


def find_new_generated_images(
    before: AssetSnapshot,
    *,
    workspace_cwd: Path | None = None,
) -> list[Path]:
    """Return image files created or updated since ``before``."""
    return _find_new_files(before, workspace_cwd=workspace_cwd, extensions=IMAGE_EXTENSIONS)


def find_new_deliverables(
    before: AssetSnapshot,
    *,
    workspace_cwd: Path | None = None,
) -> list[Path]:
    """Return new images and html/md/csv files since ``before``."""
    return _find_new_files(
        before,
        workspace_cwd=workspace_cwd,
        extensions=DELIVERABLE_EXTENSIONS,
    )