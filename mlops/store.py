from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import TYPE_CHECKING, Any, Iterator

try:                                   # POSIX only; the rest degrades gracefully
    import fcntl
except ImportError:                    # pragma: no cover - platform dependent
    fcntl = None  # type: ignore[assignment]

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .writer import MLOpsWriter

ROOT_ENV_VAR = "MLOPS_DOCS"
DEFAULT_ROOT_NAME = "mlops_docs"
HISTORY_DIR = ".history"
TRASH_DIR = ".trash"
LOCK_DIR = ".locks"
# How many previous versions of a project to keep for undo.
HISTORY_DEPTH = 25

_SLUG_STRIP = re.compile(r"[^a-z0-9]+")


def default_root() -> Path:
    """Where projects live: ``$MLOPS_DOCS`` if set, else ``./mlops_docs``.

    Point ``MLOPS_DOCS`` at one shared folder (e.g. ``~/mlops_docs``) to track
    projects from several repositories in a single dashboard.
    """
    configured = os.environ.get(ROOT_ENV_VAR, "").strip()
    return Path(configured).expanduser() if configured else Path(DEFAULT_ROOT_NAME)


def resolve_root(root: str | Path | None) -> Path:
    return default_root() if root is None else Path(root).expanduser()


def project_slug(project_name: str) -> str:
    """Turn a project name into a filesystem-safe, URL-safe identifier."""
    slug = _SLUG_STRIP.sub("-", project_name.strip().lower()).strip("-")
    return slug or "project"


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) and "project_name" in data else None


def _documents(root: str | Path | None) -> list[tuple[Path, dict[str, Any]]]:
    root_path = resolve_root(root)
    if not root_path.is_dir():
        return []
    documents = []
    for path in sorted(root_path.glob("*.json")):
        data = _read(path)
        if data is not None:
            documents.append((path, data))
    return documents


def _target_path(root: Path, project_name: str) -> Path:
    """Reuse the file already holding this project, else claim a free slug."""
    for path, data in _documents(root):
        if data.get("project_name") == project_name:
            return path
    slug = project_slug(project_name)
    candidate = root / f"{slug}.json"
    counter = 2
    while candidate.exists():
        candidate = root / f"{slug}-{counter}.json"
        counter += 1
    return candidate


# ----------------------------------------------------------------- locking

# flock is per file descriptor, not per process: opening the lock file a second
# time inside code that already holds it would block against ourselves. Public
# helpers lock on their own *and* get called from handlers that already did, so
# the lock has to be re-entrant within a process.
_HELD: dict[str, int] = {}
_HELD_GUARD = threading.Lock()


@contextmanager
def project_lock(slug: str, root: str | Path | None = None, timeout: float = 15.0) -> Iterator[None]:
    """Hold an exclusive lock on one project for the whole read-modify-write.

    Saving rewrites the entire document, so two writers — a training script
    autosaving while the dashboard saves an edit — would otherwise each load,
    change their own copy, and write it back, losing whichever finished first.
    The lock lives in its own file because :meth:`MLOpsWriter.to_json` replaces
    the document inode on every save, which would drop a lock held on it.
    """
    if fcntl is None:                              # pragma: no cover - non-POSIX
        yield
        return
    folder = resolve_root(root) / LOCK_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{safe_filename(slug)}.lock"

    key = str(path.resolve())
    with _HELD_GUARD:
        depth = _HELD.get(key, 0)
        _HELD[key] = depth + 1
    if depth:                                      # this process already holds it
        try:
            yield
        finally:
            with _HELD_GUARD:
                _HELD[key] -= 1
        return

    handle = open(path, "w", encoding="utf-8")
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"another process has been writing project '{slug}' for "
                        f"over {timeout:g}s"
                    ) from None
                time.sleep(0.05)
        yield
    finally:
        with _HELD_GUARD:
            _HELD[key] -= 1
            if _HELD[key] <= 0:
                del _HELD[key]
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


@contextmanager
def edit_project(slug: str, root: str | Path | None = None) -> Iterator["MLOpsWriter"]:
    """Load, change, and save a project with the lock held throughout.

    >>> with edit_project("granite-docling") as writer:
    ...     writer.add_action("retrain", "weekly refresh")
    """
    with project_lock(slug, root):
        writer = load_project(slug, root)
        yield writer
        save_project(writer, root)


# ------------------------------------------------------------------- saving

def _snapshot(path: Path, root: Path, slug: str) -> None:
    """Keep the document's previous contents so the change can be undone."""
    if not path.is_file():
        return
    folder = root / HISTORY_DIR / safe_filename(slug)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    target = folder / f"{stamp}-{int(time.monotonic() * 1000) % 100000}.json"
    shutil.copy2(path, target)
    for stale in sorted(folder.glob("*.json"))[:-HISTORY_DEPTH]:
        stale.unlink(missing_ok=True)


def save_project(writer: "MLOpsWriter", root: str | Path | None = None) -> Path:
    """Persist a writer as JSON under ``root`` so the web dashboard can read it."""
    root_path = resolve_root(root)
    root_path.mkdir(parents=True, exist_ok=True)
    path = _target_path(root_path, writer.project_name)
    _snapshot(path, root_path, path.stem)
    writer.to_json(path)
    return path


# --------------------------------------------------------- undo and deletion

def history(slug: str, root: str | Path | None = None) -> list[Path]:
    """Previous versions of a project, oldest first."""
    folder = resolve_root(root) / HISTORY_DIR / safe_filename(slug)
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def undo_project(slug: str, root: str | Path | None = None) -> "MLOpsWriter":
    """Restore the project to how it looked before the last save.

    The current contents are snapshotted first, so an undo is itself undoable.
    """
    from .writer import MLOpsWriter

    with project_lock(slug, root):
        root_path = resolve_root(root)
        versions = history(slug, root)
        if not versions:
            raise LookupError(f"no earlier version of '{slug}' to go back to")
        previous = versions[-1]
        current = project_path(slug, root)
        restored = MLOpsWriter.from_dict(json.loads(previous.read_text(encoding="utf-8")))
        if current is not None:
            _snapshot(current, root_path, slug)
        previous.unlink(missing_ok=True)
        target = current if current is not None else root_path / f"{slug}.json"
        restored.to_json(target)
        restored._root = root_path
        return restored


def delete_project(slug: str, root: str | Path | None = None) -> Path:
    """Move a project to the trash. Reversible with :func:`restore_project`."""
    with project_lock(slug, root):
        root_path = resolve_root(root)
        path = project_path(slug, root)
        if path is None:
            raise KeyError(f"project '{slug}' not found in {root_path}")
        folder = root_path / TRASH_DIR
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        target = folder / f"{slug}-{stamp}.json"
        shutil.move(str(path), target)
        return target


def trashed_projects(root: str | Path | None = None) -> list[Path]:
    folder = resolve_root(root) / TRASH_DIR
    return sorted(folder.glob("*.json"), reverse=True) if folder.is_dir() else []


def restore_project(slug: str, root: str | Path | None = None) -> Path:
    """Bring the most recently trashed copy of a project back."""
    root_path = resolve_root(root)
    matches = [p for p in trashed_projects(root) if p.name.startswith(f"{slug}-")]
    if not matches:
        raise LookupError(f"nothing in the trash for '{slug}'")
    target = root_path / f"{slug}.json"
    if target.exists():
        raise FileExistsError(f"'{slug}' already exists; rename it before restoring")
    shutil.move(str(matches[0]), target)
    return target


def last_activity(document: dict[str, Any]) -> str:
    """Most recent timestamp anywhere in the document (ISO-8601 sorts lexically)."""
    stamps = [document.get("created_at", ""), document.get("draft_updated_at", "")]
    for node in document.get("nodes", []):
        stamps += [node.get("created_at", ""), node.get("updated_at", "")]
        stamps += [item.get("added_at", "") for item in node.get("attachments", [])]
        stamps += [change.get("timestamp", "") for change in node.get("data", {}).get("changes", [])]
    # Documents written before the node graph still list activity correctly.
    for action in document.get("actions", []):
        stamps += [action.get("timestamp", ""), action.get("updated_at", "")]
    for run in document.get("training_runs", []):
        stamps += [run.get("timestamp", ""), run.get("completed_at", "")]
    for artifact in document.get("artifacts", []):
        stamps.append(artifact.get("updated_at", ""))
    for dataset in document.get("datasets", {}).values():
        stamps.append(dataset.get("updated_at", ""))
        stamps += [change.get("timestamp", "") for change in dataset.get("changes", [])]
    return max((stamp for stamp in stamps if stamp), default="")


def summarize_project(slug: str, document: dict[str, Any]) -> dict[str, Any]:
    """Compact record used by the dashboard's project list."""
    from .nodes import counts_by_type
    from .writer import legacy_to_nodes

    nodes = document.get("nodes")
    if nodes is None:  # legacy document, not yet re-saved in node form
        nodes = legacy_to_nodes(document)
    counts = counts_by_type(nodes)
    return {
        "slug": slug,
        "project_name": document.get("project_name", slug),
        "objective": document.get("objective", ""),
        "created_at": document.get("created_at", ""),
        "last_activity": last_activity(document),
        "counts": {**counts, "nodes": len(nodes)},
    }


def list_projects(root: str | Path | None = None) -> list[dict[str, Any]]:
    """Summaries of every saved project, most recently active first."""
    summaries = [summarize_project(path.stem, data) for path, data in _documents(root)]
    summaries.sort(key=lambda item: (item["last_activity"], item["project_name"]), reverse=True)
    return summaries


def get_project(slug: str, root: str | Path | None = None) -> dict[str, Any] | None:
    """Full document for one slug, or ``None`` when it is not stored under ``root``."""
    for path, data in _documents(root):
        if path.stem == slug:
            return data
    return None


def load_project(slug: str, root: str | Path | None = None) -> "MLOpsWriter":
    """Rehydrate a saved project into a writer so tracking can continue."""
    from .writer import MLOpsWriter

    document = get_project(slug, root)
    if document is None:
        raise KeyError(f"project '{slug}' not found in {resolve_root(root)}")
    writer = MLOpsWriter.from_dict(document)
    writer._root = resolve_root(root)
    return writer


def create_project(
    project_name: str,
    objective: str = "",
    root: str | Path | None = None,
) -> "MLOpsWriter":
    """Start a new project and save it straight away.

    Raises ``FileExistsError`` when a project of that name is already tracked.
    """
    from .writer import MLOpsWriter

    if not project_name.strip():
        raise ValueError("project name must not be empty")
    for _, data in _documents(root):
        if data.get("project_name") == project_name:
            raise FileExistsError(f"project '{project_name}' already exists")
    writer = MLOpsWriter(project_name=project_name.strip(), objective=objective.strip())
    writer.save(root)
    return writer


def project_path(slug: str, root: str | Path | None = None) -> Path | None:
    """Path of the file backing ``slug``, or ``None`` when it is not stored."""
    for path, _ in _documents(root):
        if path.stem == slug:
            return path
    return None


# ------------------------------------------------------------------ attachments

ATTACHMENTS_DIR = "attachments"
MAX_ATTACHMENT_BYTES = 32 * 1024 * 1024

_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(filename: str) -> str:
    """Reduce an uploaded name to a bare, safe basename."""
    name = _UNSAFE_NAME.sub("-", Path(str(filename)).name).strip("-.")
    if not name or name in {".", ".."}:
        raise ValueError("attachment filename is not usable")
    return name[:120]


def attachment_dir(slug: str, node_id: str, root: str | Path | None = None) -> Path:
    """Folder holding the files copied in for one node."""
    return resolve_root(root) / ATTACHMENTS_DIR / safe_filename(slug) / safe_filename(node_id)


def store_attachment(
    slug: str,
    node_id: str,
    filename: str,
    data: bytes,
    root: str | Path | None = None,
) -> Path:
    """Copy bytes into the docs folder, without overwriting an existing file."""
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise ValueError(f"attachment is larger than {MAX_ATTACHMENT_BYTES // (1024 * 1024)}MB")
    folder = attachment_dir(slug, node_id, root)
    folder.mkdir(parents=True, exist_ok=True)
    name = safe_filename(filename)
    target = folder / name
    stem, suffix = Path(name).stem, Path(name).suffix
    counter = 2
    while target.exists():
        target = folder / f"{stem}-{counter}{suffix}"
        counter += 1
    target.write_bytes(data)
    return target


def attachment_path(
    slug: str,
    node_id: str,
    filename: str,
    root: str | Path | None = None,
) -> Path | None:
    """Resolve a stored attachment, or ``None`` if it is not in this project's folder."""
    folder = attachment_dir(slug, node_id, root)
    try:
        target = (folder / safe_filename(filename)).resolve()
        if target.is_file() and target.parent == folder.resolve():
            return target
    except (OSError, ValueError):
        return None
    return None


def delete_attachment(
    slug: str,
    node_id: str,
    filename: str,
    root: str | Path | None = None,
) -> bool:
    target = attachment_path(slug, node_id, filename, root)
    if target is None:
        return False
    target.unlink()
    return True
