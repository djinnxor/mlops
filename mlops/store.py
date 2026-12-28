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


def _document(slug: str, root: str | Path | None) -> tuple[Path, dict[str, Any]] | None:
    """The one file backing ``slug``, without reading every other project."""
    root_path = resolve_root(root)
    name = f"{slug}.json"
    # Listing the folder keeps the match exact on case-insensitive filesystems
    # and means a slug can never reach outside the folder.
    if not root_path.is_dir() or name not in os.listdir(root_path):
        return None
    data = _read(root_path / name)
    return None if data is None else (root_path / name, data)


def _target_path(root: Path, project_name: str) -> Path:
    """Reuse the file already holding this project, else claim a free slug."""
    slug = project_slug(project_name)
    likely = _document(slug, root)
    if likely is not None and likely[1].get("project_name") == project_name:
        return likely[0]
    for path, data in _documents(root):
        if data.get("project_name") == project_name:
            return path
    candidate = root / f"{slug}.json"
    counter = 2
    while candidate.exists():
        candidate = root / f"{slug}-{counter}.json"
        counter += 1
    return candidate


def slug_for(project_name: str, root: str | Path | None = None) -> str:
    """The slug a project is stored under, which is not always its plain slug:
    "a b" and "a-b" both reduce to ``a-b``, so the second is kept as ``a-b-2``."""
    return _target_path(resolve_root(root), project_name).stem


# ----------------------------------------------------------------- locking

class _Lock:
    """In-process state of one project's lock."""

    def __init__(self) -> None:
        self.thread_lock = threading.RLock()       # flock does not separate threads
        self.users = 0
        self.depth = 0
        self.handle: Any = None


# flock is per file descriptor: opening the lock file a second time inside code
# that already holds it would block against ourselves. Public helpers lock on
# their own *and* get called from handlers that already did, so the lock is
# re-entrant within a thread, while other threads and processes wait.
_HELD: dict[str, _Lock] = {}
_HELD_GUARD = threading.Lock()


def _flock(path: Path, slug: str, deadline: float, timeout: float) -> Any:
    handle = open(path, "w", encoding="utf-8")
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return handle
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"another process has been writing project '{slug}' for "
                        f"over {timeout:g}s"
                    ) from None
                time.sleep(0.05)
    except BaseException:
        handle.close()
        raise


@contextmanager
def project_lock(slug: str, root: str | Path | None = None, timeout: float = 15.0) -> Iterator[None]:
    """Hold an exclusive lock on one project for the whole read-modify-write.

    Saving rewrites the entire document, so two writers must not interleave.
    The lock lives in its own file because :meth:`MLOpsWriter.to_json` replaces
    the document inode on every save, which would drop a lock held on it.
    """
    folder = resolve_root(root) / LOCK_DIR
    path = folder / f"{safe_filename(slug)}.lock"
    folder.mkdir(parents=True, exist_ok=True)
    key = str(path.resolve())
    deadline = time.monotonic() + timeout

    with _HELD_GUARD:
        lock = _HELD.setdefault(key, _Lock())
        lock.users += 1
    try:
        if not lock.thread_lock.acquire(timeout=max(timeout, 0)):
            raise TimeoutError(
                f"another thread has been writing project '{slug}' for over {timeout:g}s"
            )
        try:
            if lock.depth == 0 and fcntl is not None:
                lock.handle = _flock(path, slug, deadline, timeout)
            lock.depth += 1
            try:
                yield
            finally:
                lock.depth -= 1
                if lock.depth == 0 and lock.handle is not None:
                    lock.handle.close()            # closing releases the flock
                    lock.handle = None
        finally:
            lock.thread_lock.release()
    finally:
        with _HELD_GUARD:
            lock.users -= 1
            if lock.users == 0:
                del _HELD[key]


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

def _stamp() -> str:
    """A UTC time that sorts correctly as text, even within one second."""
    now = time.time_ns()
    seconds = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now // 10**9))
    return f"{seconds}-{now % 10**9:09d}"


def _snapshot(path: Path, root: Path, slug: str) -> Path | None:
    """Keep the document's previous contents so the change can be undone."""
    if not path.is_file():
        return None
    folder = root / HISTORY_DIR / safe_filename(slug)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{_stamp()}.json"
    shutil.copy2(path, target)
    return target


def _prune(root: Path, slug: str) -> None:
    for stale in history(slug, root)[:-HISTORY_DEPTH]:
        stale.unlink(missing_ok=True)


def _absorb(writer: "MLOpsWriter", path: Path, root: Path) -> None:
    """Fold in whatever reached the file since this writer last read it."""
    from .merge import merge_documents, same
    from .writer import MLOpsWriter

    stored = _read(path)
    if stored is None:
        return
    # Also refuses a document written by a newer version of this package.
    theirs = MLOpsWriter.from_dict(stored).plain()
    if writer._base is None or writer._base_path != path.resolve() or same(theirs, writer._base):
        return
    merged, renamed = merge_documents(writer._base, writer.plain(), theirs)
    writer._adopt(merged, renamed)
    for old, new in renamed.items():
        node = writer.get_node(new)
        for attachment in node["attachments"]:
            source = attachment.get("filename") and attachment_path(
                path.stem, old, attachment["filename"], root)
            if source:
                attachment["filename"] = store_attachment(
                    path.stem, new, source.name, source.read_bytes(), root).name


def save_project(writer: "MLOpsWriter", root: str | Path | None = None) -> Path:
    """Persist a writer as JSON under ``root`` so the web dashboard can read it.

    Changes another process saved in the meantime are merged, not overwritten.
    """
    root_path = resolve_root(root)
    root_path.mkdir(parents=True, exist_ok=True)
    while True:
        path = _target_path(root_path, writer.project_name)
        with project_lock(path.stem, root_path):
            if _target_path(root_path, writer.project_name) != path:
                continue                           # someone claimed that slug first
            _absorb(writer, path, root_path)
            if not path.exists():
                # Leftovers of a deleted project must not become our undo history.
                _set_history_aside(path.stem, root_path, f"{path.stem}-{_stamp()}")
            elif path.read_text(encoding="utf-8") == writer.to_text():
                writer._remember(path)
                return path                        # nothing changed, so nothing to undo
            snapshot = _snapshot(path, root_path, path.stem)
            try:
                writer.to_json(path)
            except BaseException:
                if snapshot is not None:
                    snapshot.unlink(missing_ok=True)
                raise
            _prune(root_path, path.stem)
            writer._remember(path)
            return path


# --------------------------------------------------------- undo and deletion

def history(slug: str, root: str | Path | None = None) -> list[Path]:
    """Previous versions of a project, oldest first."""
    folder = resolve_root(root) / HISTORY_DIR / safe_filename(slug)
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def undo_project(slug: str, root: str | Path | None = None) -> "MLOpsWriter":
    """Restore the project to how it looked before the last save.

    The current contents are snapshotted first, so an undo is itself undoable.
    Right after :func:`delete_project`, it brings the project back.
    """
    from .writer import MLOpsWriter

    with project_lock(slug, root):
        root_path = resolve_root(root)
        current = project_path(slug, root)
        if current is None and _trashed_copies(slug, root):
            restore_project(slug, root)
            return load_project(slug, root)
        versions = history(slug, root)
        if not versions:
            raise LookupError(f"no earlier version of '{slug}' to go back to")
        previous = versions[-1]
        restored = MLOpsWriter.from_dict(json.loads(previous.read_text(encoding="utf-8")))
        target = current if current is not None else root_path / f"{slug}.json"
        _snapshot(target, root_path, slug)
        restored.to_json(target)
        previous.unlink(missing_ok=True)
        _prune(root_path, slug)
        _recover_attachments(restored, slug, root_path)
        restored._root = root_path
        restored._remember(target)
        return restored


def _set_history_aside(slug: str, root: Path, name: str) -> None:
    folder = root / HISTORY_DIR / safe_filename(slug)
    if folder.is_dir():
        (root / TRASH_DIR).mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), root / TRASH_DIR / f"{name}.history")


def delete_project(slug: str, root: str | Path | None = None) -> Path:
    """Move a project to the trash. Reversible with :func:`restore_project`."""
    with project_lock(slug, root):
        root_path = resolve_root(root)
        path = project_path(slug, root)
        if path is None:
            raise KeyError(f"project '{slug}' not found in {root_path}")
        folder = root_path / TRASH_DIR
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{slug}-{_stamp()}.json"
        shutil.move(str(path), target)
        _set_history_aside(slug, root_path, target.stem)
        return target


def trashed_projects(root: str | Path | None = None) -> list[Path]:
    folder = resolve_root(root) / TRASH_DIR
    return sorted(folder.glob("*.json"), reverse=True) if folder.is_dir() else []


def _trashed_copies(slug: str, root: str | Path | None) -> list[Path]:
    # Matching the whole name keeps "foo" from claiming "foo-bar".
    pattern = re.compile(rf"{re.escape(slug)}-\d{{8}}-\d{{6}}(-\d{{9}})?")
    return [path for path in trashed_projects(root) if pattern.fullmatch(path.stem)]


def restore_project(slug: str, root: str | Path | None = None) -> Path:
    """Bring the most recently trashed copy of a project back."""
    with project_lock(slug, root):
        root_path = resolve_root(root)
        matches = _trashed_copies(slug, root)
        if not matches:
            raise LookupError(f"nothing in the trash for '{slug}'")
        target = root_path / f"{slug}.json"
        if target.exists():
            raise FileExistsError(f"'{slug}' already exists; rename it before restoring")
        shutil.move(str(matches[0]), target)
        kept = root_path / TRASH_DIR / f"{matches[0].stem}.history"
        folder = root_path / HISTORY_DIR / safe_filename(slug)
        if kept.is_dir() and not folder.exists():
            folder.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(kept), folder)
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
    from .nodes import counts_by_type

    summaries = []
    for path, data in _documents(root):
        try:
            summaries.append(summarize_project(path.stem, data))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            # One damaged file must not hide every other project.
            summaries.append({
                "slug": path.stem, "project_name": str(data.get("project_name") or path.stem),
                "objective": f"this file cannot be read: {type(error).__name__}: {error}",
                "created_at": "", "last_activity": "",
                "counts": {**counts_by_type([]), "nodes": 0},
            })
    summaries.sort(key=lambda item: (item["last_activity"], item["project_name"]), reverse=True)
    return summaries


def get_project(slug: str, root: str | Path | None = None) -> dict[str, Any] | None:
    """Full document for one slug, or ``None`` when it is not stored under ``root``."""
    found = _document(slug, root)
    return found[1] if found else None


def load_project(slug: str, root: str | Path | None = None) -> "MLOpsWriter":
    """Rehydrate a saved project into a writer so tracking can continue."""
    from .writer import MLOpsWriter

    found = _document(slug, root)
    if found is None:
        raise KeyError(f"project '{slug}' not found in {resolve_root(root)}")
    path, document = found
    writer = MLOpsWriter.from_dict(document)
    writer._root = resolve_root(root)
    writer._remember(path)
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

    project_name = project_name.strip()
    if not project_name:
        raise ValueError("project name must not be empty")
    for _, data in _documents(root):
        if data.get("project_name") == project_name:
            raise FileExistsError(f"project '{project_name}' already exists")
    writer = MLOpsWriter(project_name=project_name, objective=objective.strip())
    writer.save(root)
    return writer


def project_path(slug: str, root: str | Path | None = None) -> Path | None:
    """Path of the file backing ``slug``, or ``None`` when it is not stored."""
    found = _document(slug, root)
    return found[0] if found else None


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


def _attachment_trash(slug: str, node_id: str, root: str | Path | None) -> Path:
    return (resolve_root(root) / TRASH_DIR / ATTACHMENTS_DIR
            / safe_filename(slug) / safe_filename(node_id))


def _recover_attachments(writer: "MLOpsWriter", slug: str, root: Path) -> None:
    """Put back the files an undone change had removed."""
    for node in writer.nodes:
        for attachment in node["attachments"]:
            name = attachment.get("filename")
            if not name:
                continue
            trashed = _attachment_trash(slug, node["id"], root) / name
            live = attachment_dir(slug, node["id"], root) / name
            if trashed.is_file() and not live.exists():
                live.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(trashed), live)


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
    # Names in the trash stay reserved, so an undo can put those files back.
    trash = _attachment_trash(slug, node_id, root)
    while target.exists() or (trash / target.name).exists():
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
    """Move a stored file to the trash, so undoing the change can restore it."""
    target = attachment_path(slug, node_id, filename, root)
    if target is None:
        return False
    trash = _attachment_trash(slug, node_id, root)
    trash.mkdir(parents=True, exist_ok=True)
    os.replace(target, trash / target.name)
    return True
