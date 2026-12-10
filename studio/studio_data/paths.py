"""Confine metadata-derived paths to their configured storage directory."""

import os
from pathlib import Path, PurePosixPath

from .errors import InputValidationError


def child_path(root: Path, relative: str) -> Path:
    """Return a contained path without following symlinked descendants.

    The root is trusted local configuration. Relative components come from
    metadata, so reject traversal before touching the filesystem and construct
    every component as a basename. Configured roots may themselves be relocated.
    """
    if not isinstance(relative, str) or not relative or "\\" in relative or "\x00" in relative:
        raise InputValidationError("Storage paths must be nonempty relative names.")
    parts = PurePosixPath(relative).parts
    if not parts or PurePosixPath(relative).is_absolute() or any(part in (".", "..") for part in parts):
        raise InputValidationError("Storage paths cannot be absolute or traverse parent directories.")
    base = Path(root).resolve()
    candidate = base
    for part in parts:
        candidate = candidate / os.path.basename(part)
        if candidate.is_symlink():
            raise InputValidationError("Storage paths cannot contain symbolic links.")
    resolved = candidate.resolve()
    if os.path.commonpath((str(base), str(resolved))) != str(base):
        raise InputValidationError("Storage path escapes its configured directory.")
    return resolved


def confined_path(root: Path, path: Path) -> Path:
    """Check a path written through an equivalent spelling of a trusted root.

    Resolve only ancestors until the configured root is found. Preserve the
    remaining components for child_path so a system/root alias is accepted but
    a symlink within the storage directory cannot disappear during resolution.
    """
    base = Path(root).resolve()
    absolute = Path(path).absolute()
    for ancestor in reversed(absolute.parents):
        if ancestor.resolve() == base:
            return child_path(base, absolute.relative_to(ancestor).as_posix())
    raise InputValidationError("Storage path escapes its configured directory.")
