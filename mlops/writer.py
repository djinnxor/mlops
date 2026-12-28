from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields as dataclasses_fields
import json
import os
from pathlib import Path
import tempfile
import platform
import subprocess
import time
from typing import Any, Iterator, Sequence
from urllib.parse import urlparse
import warnings

from . import nodes as nodes_mod
from .metrics import evaluate
from .nodes import ARTIFACT_KINDS, DATASET_SPLITS, EXPERIMENT_MODES, EXPERIMENT_STATUSES
from .nodes import timestamp as _timestamp
from .utils import is_number, metric_is_lower_better

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"}

# The shape of a saved document. Bump this whenever the on-disk format changes
# in a way older code would misread, and teach `from_dict` how to upgrade.
#   1 - flat collections: actions / datasets / training_runs / artifacts
#   2 - the node graph: one `nodes` list, plus the project-level side note
#   3 - project-level `evaluations`: benchmark reports scoring several models
SCHEMA_VERSION = 3


def _native(value: Any) -> Any:
    """Turn a NumPy or torch scalar or array into plain Python; pass the rest through."""
    for method in ("tolist", "item"):              # tolist also covers whole arrays
        convert = getattr(value, method, None)
        if callable(convert):
            return convert()
    return value


def _native_values(values: dict[str, Any] | None) -> dict[str, Any]:
    return {name: _native(value) for name, value in (values or {}).items()}


def _encode(value: Any) -> Any:
    """Last resort when writing JSON, so an odd value never costs a whole run."""
    converted = _native(value)
    if converted is not value:
        return converted
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    return str(value)


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _environment() -> dict[str, str]:
    """Metadata captured automatically with every run, for reproducibility."""
    environment = {"python": platform.python_version(), "platform": platform.platform()}
    commit = _git_commit()
    if commit:
        environment["git_commit"] = commit
    return environment


def _validate_data_ref(data_ref: str) -> None:
    if not data_ref.strip():
        raise ValueError("dataset reference must not be empty")

    parsed = urlparse(data_ref)
    if parsed.scheme in {"http", "https"}:
        if not parsed.netloc:
            raise ValueError("http(s) dataset reference must include a host")
        return
    if parsed.scheme in {"s3", "gs"}:
        if not parsed.netloc or not parsed.path:
            raise ValueError("cloud dataset reference must include bucket and path")
        return
    if parsed.scheme == "file":
        if not parsed.path:
            raise ValueError("file dataset reference must include a path")
        return
    if parsed.scheme:
        if len(parsed.scheme) == 1 and data_ref[1:3] in {":\\", ":/"}:
            return
        raise ValueError("dataset reference must use a supported URL/URI scheme")
    if (
        Path(data_ref).expanduser().is_absolute()
        or data_ref.startswith("./")
        or data_ref.startswith("../")
        or Path(data_ref).name
    ):
        return
    raise ValueError("dataset reference must be a URL, URI, or filesystem path")


def attachment_type_for(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix == ".pdf":
        return "pdf"
    return "file"


# --------------------------------------------------------------------- legacy

def legacy_to_nodes(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a pre-node document into the node graph, losslessly.

    The earliest action becomes the root; datasets, runs and artifacts keep the
    lineage that was implied by ``derived_from`` and ``run_id`` and fall back to
    the root when nothing else is known.
    """
    actions = sorted(data.get("actions", []), key=lambda item: item.get("timestamp", ""))
    datasets = data.get("datasets", {})
    runs = data.get("training_runs", [])
    artifacts = data.get("artifacts", [])
    if not (actions or datasets or runs or artifacts):
        return []

    nodes: list[dict[str, Any]] = []
    created = data.get("created_at", _timestamp())

    def add(node_id: str, node_type: str, title: str, summary: str, parents: list[str],
            payload: dict[str, Any], created_at: str, updated_at: str) -> dict[str, Any]:
        node = {
            "id": node_id,
            "type": node_type,
            "title": title or node_id,
            "summary": summary,
            "parents": parents,
            "created_at": created_at or created,
            "updated_at": updated_at or created_at or created,
            "attachments": [],
            "data": payload,
        }
        nodes.append(node)
        return node

    if actions:
        first = actions[0]
        root = add(
            first.get("id") or "act-001", "action", first.get("title", "Project start"),
            first.get("details", ""), [], {"category": first.get("category", "operation")},
            first.get("timestamp", created), first.get("updated_at", ""),
        )
        rest = actions[1:]
    else:
        root = add("act-001", "action", "Project start", "Imported from an earlier document.",
                   [], {"category": "operation"}, created, created)
        rest = []
    root_id = root["id"]

    for index, action in enumerate(rest, start=2):
        add(action.get("id") or f"act-{index:03d}", "action", action.get("title", "action"),
            action.get("details", ""), [root_id], {"category": action.get("category", "operation")},
            action.get("timestamp", created), action.get("updated_at", ""))

    dataset_ids: dict[str, str] = {}
    for index, (name, dataset) in enumerate(datasets.items(), start=1):
        dataset_ids[name] = f"ds-{index:03d}"
    for name, dataset in datasets.items():
        parents = [dataset_ids[parent] for parent in dataset.get("derived_from", []) if parent in dataset_ids]
        add(dataset_ids[name], "dataset", name, dataset.get("note", ""), parents or [root_id],
            {
                "name": name,
                "version": 1,
                "split": "train",
                "data_ref": dataset.get("data_ref", ""),
                "changes": list(dataset.get("changes", [])),
            },
            dataset.get("updated_at", created), dataset.get("updated_at", ""))

    run_ids: dict[str, str] = {}
    for index, run in enumerate(runs, start=1):
        run_id = run.get("run_id") or f"exp-{index:03d}"
        run_ids[run_id] = run_id
        dataset_id = dataset_ids.get(run.get("dataset_name", ""))
        add(run_id, "experiment", run.get("model_name", "run"), run.get("notes", ""),
            [dataset_id] if dataset_id else [root_id],
            {
                "mode": "training",
                "model_name": run.get("model_name", ""),
                "architecture": run.get("architecture", ""),
                "parameters": dict(run.get("parameters") or run.get("hyperparameters") or {}),
                "metrics": dict(run.get("metrics", {})),
                "status": run.get("status", "completed"),
                "duration_seconds": run.get("duration_seconds", 0.0),
                "environment": dict(run.get("environment", {})),
                "error": run.get("error", ""),
                "dataset_roles": {dataset_id: "train"} if dataset_id else {},
            },
            run.get("timestamp", created), run.get("completed_at", ""))

    artifact_ids = {artifact["name"]: f"art-{index:03d}" for index, artifact in enumerate(artifacts, start=1)}
    for artifact in artifacts:
        parents = []
        if artifact.get("run_id") in run_ids:
            parents.append(artifact["run_id"])
        parents += [artifact_ids[parent] for parent in artifact.get("derived_from", []) if parent in artifact_ids]
        add(artifact_ids[artifact["name"]], "artifact", artifact["name"], artifact.get("note", ""),
            parents or [root_id],
            {"artifact_ref": artifact.get("artifact_ref", ""), "kind": artifact.get("kind", "model")},
            artifact.get("timestamp", created), artifact.get("updated_at", ""))

    return nodes


def _repair(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalise a loaded graph: known parents only, one root, no orphans."""
    known = {node["id"] for node in nodes}
    for node in nodes:
        node.setdefault("summary", "")
        node.setdefault("attachments", [])
        node.setdefault("data", {})
        node.setdefault("updated_at", node.get("created_at", ""))
        node["parents"] = [parent for parent in node.get("parents", []) if parent in known and parent != node["id"]]
    root_id = next((node["id"] for node in nodes if not node["parents"]), None)
    for node in nodes:
        if not node["parents"] and node["id"] != root_id:
            node["parents"] = [root_id]
    return nodes


class RunLogger:
    """Handle yielded by :meth:`MLOpsWriter.run` for logging a training run."""

    def __init__(self, writer: "MLOpsWriter", node: dict[str, Any]) -> None:
        self._writer = writer
        self.node = node

    @property
    def run_id(self) -> str:
        return self.node["id"]

    @property
    def record(self) -> dict[str, Any]:
        """The experiment payload (parameters, metrics, status, ...)."""
        return self.node["data"]

    def _touch(self) -> None:
        self.node["updated_at"] = _timestamp()

    def log_params(self, params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        """Record hyperparameters, learning rate, or any other run setting."""
        self.node["data"]["parameters"].update(_native_values({**(params or {}), **kwargs}))
        self._touch()
        return self.node["data"]["parameters"]

    def set_architecture(self, architecture: str) -> None:
        """Record the architecture choice behind this run."""
        self.node["data"]["architecture"] = architecture
        self._touch()

    def log_metrics(self, metrics: dict[str, float] | None = None, **kwargs: Any) -> dict[str, float]:
        """Record evaluation metrics as they become available.

        Metrics are merged, so results measured later add to what is there
        rather than replacing it.
        """
        self.node["data"]["metrics"].update(_native_values({**(metrics or {}), **kwargs}))
        self._touch()
        return self.node["data"]["metrics"]

    def log_evaluation(
        self,
        y_true: Sequence[Any],
        y_pred: Sequence[Any],
        *,
        prefix: str = "",
        positive_label: Any | None = None,
        average: str | None = None,
    ) -> dict[str, float]:
        """Compute accuracy/precision/recall/f1 from predictions and log them."""
        scores = evaluate(y_true, y_pred, positive_label=positive_label, average=average)
        self.log_metrics({f"{prefix}{name}": value for name, value in scores.items()})
        return scores

    def log_artifact(
        self,
        name: str,
        artifact_ref: str,
        kind: str = "model",
        note: str = "",
        derived_from: str | Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Register an artifact produced by this run (model file, export, report)."""
        return self._writer.add_artifact(
            name,
            artifact_ref,
            kind=kind,
            run_id=self.run_id,
            note=note,
            derived_from=derived_from,
        )

    def attach_link(self, url: str, label: str = "") -> dict[str, Any]:
        return self._writer.attach_link(self.node, url, label)

    def attach_path(self, path: str, label: str = "") -> dict[str, Any]:
        return self._writer.attach_path(self.node, path, label)

    def attach_file(self, source_path: str | Path, label: str = "") -> dict[str, Any]:
        return self._writer.attach_file(self.node, source_path, label)


@dataclass
class MLOpsWriter:
    project_name: str
    schema_version: int = SCHEMA_VERSION
    objective: str = ""
    created_at: str = field(default_factory=_timestamp)
    nodes: list[dict[str, Any]] = field(default_factory=list)
    utilities: dict[str, Any] = field(default_factory=dict)
    # A free-text scratchpad for the project. Deliberately not a node: it holds
    # the thinking that has no place in the graph yet.
    draft: str = ""
    draft_updated_at: str = ""
    # Benchmark reports. They score several nodes against each other, so they
    # belong to the project rather than to any single node.
    evaluations: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Folder this project was last saved to/loaded from; enables run autosave.
        self._root: str | Path | None = None
        # The document as last read or written, and where: what a save compares
        # against to notice changes made by someone else.
        self._base: dict[str, Any] | None = None
        self._base_path: Path | None = None
        _repair(self.nodes)

    # -------------------------------------------------------------- selectors

    @property
    def root(self) -> dict[str, Any] | None:
        """The origin node every other node descends from."""
        return next((node for node in self.nodes if not node.get("parents")), None)

    def nodes_of_type(self, node_type: str) -> list[dict[str, Any]]:
        return [node for node in self.nodes if node.get("type") == node_type]

    @property
    def action_nodes(self) -> list[dict[str, Any]]:
        return self.nodes_of_type("action")

    @property
    def note_nodes(self) -> list[dict[str, Any]]:
        return self.nodes_of_type("note")

    @property
    def dataset_versions(self) -> list[dict[str, Any]]:
        return self.nodes_of_type("dataset")

    @property
    def experiments(self) -> list[dict[str, Any]]:
        return self.nodes_of_type("experiment")

    @property
    def artifact_nodes(self) -> list[dict[str, Any]]:
        return self.nodes_of_type("artifact")

    def get_node(self, node: str | dict[str, Any]) -> dict[str, Any]:
        """Look a node up by id, or pass one straight through."""
        if isinstance(node, dict):
            return node
        return nodes_mod.require(self.nodes, node)

    def ancestors(self, node: str | dict[str, Any]) -> list[dict[str, Any]]:
        """Where this node came from, nearest ancestors last."""
        found = nodes_mod.ancestors(self.nodes, self.get_node(node)["id"])
        return [item for item in self.nodes if item["id"] in found]

    def children(self, node: str | dict[str, Any]) -> list[dict[str, Any]]:
        node_id = self.get_node(node)["id"]
        return [item for item in self.nodes if node_id in item.get("parents", [])]

    def graph(self) -> dict[str, Any]:
        return nodes_mod.graph(self.nodes)

    # Kept so existing callers and exports keep working.
    lineage = graph

    # ------------------------------------------------------------------ nodes

    def _resolve_parents(self, parents: str | Sequence[str] | None) -> list[str]:
        """``None`` attaches to the project root; anything else is taken as given."""
        if parents is not None:
            return [self.get_node(parent)["id"] if isinstance(parent, dict) else parent
                    for parent in nodes_mod.as_list(parents)]
        root = self.root
        return [root["id"]] if root else []

    def add_node(
        self,
        node_type: str,
        title: str,
        parents: str | Sequence[str] = (),
        summary: str = "",
        **data: Any,
    ) -> dict[str, Any]:
        """Add a node. Only the first node in a project may omit parents."""
        node = nodes_mod.new_node(
            node_type, title, self.nodes, nodes_mod.as_list(parents), summary, data
        )
        self.nodes.append(node)
        return node

    def edit_node(
        self,
        node: str | dict[str, Any],
        title: str | None = None,
        summary: str | None = None,
        parents: Sequence[str] | None = None,
        **data: Any,
    ) -> dict[str, Any]:
        """Edit a node in place and stamp its last-edited time."""
        entry = self.get_node(node)
        if title is None and summary is None and parents is None and not data:
            raise ValueError("edit_node needs at least one field to change")
        # Check everything first, so a refused edit leaves the node untouched.
        if title is not None and not title.strip():
            raise ValueError("node title must not be empty")
        if parents is not None:
            parents = nodes_mod.validate_parents(
                self.nodes, nodes_mod.as_list(parents), node_id=entry["id"]
            )
        self._validate_data(entry["type"], data)

        if title is not None:
            entry["title"] = title.strip()
        if summary is not None:
            entry["summary"] = summary
        if parents is not None:
            entry["parents"] = parents
        entry["data"].update(data)
        entry["updated_at"] = _timestamp()
        return entry

    def delete_node(self, node: str | dict[str, Any]) -> dict[str, Any]:
        """Remove a node, keeping everything below it attached.

        Its children inherit its parents, so a node deleted from the middle of a
        chain closes the gap rather than orphaning its descendants. Deleting the
        root is only allowed when there is nothing left to re-root, or exactly
        one child to take its place — otherwise the project would end up with
        several origins and no way to choose between them.
        """
        entry = self.get_node(node)
        node_id = entry["id"]
        children = self.children(node_id)

        if not entry["parents"] and children:          # this is the root
            if len(children) > 1:
                raise ValueError(
                    f"{node_id} is the root and {len(children)} nodes hang off it — "
                    "delete or re-parent all but one of them first"
                )
        for child in children:
            inherited = [p for p in entry["parents"] if p != child["id"]]
            kept = [p for p in child["parents"] if p != node_id]
            child["parents"] = kept + [p for p in inherited if p not in kept]
            child["updated_at"] = _timestamp()

        # An experiment must not keep pointing at a dataset that is gone.
        for other in self.experiments:
            roles = other["data"].get("dataset_roles", {})
            if node_id in roles:
                del roles[node_id]
        # Ids are reused, so a leftover link would later credit the wrong run.
        for report in self.evaluations:
            for row in report["rows"]:
                if row.get("node") == node_id:
                    row["node"] = None

        self._drop_attachments(entry)
        self.nodes.remove(entry)
        return entry

    def _drop_attachments(self, node: dict[str, Any]) -> None:
        from .store import delete_attachment, slug_for

        for attachment in node.get("attachments", []):
            if attachment.get("filename"):
                try:
                    delete_attachment(
                        slug_for(self.project_name, self._root), node["id"],
                        attachment["filename"], self._root,
                    )
                except (OSError, ValueError):
                    pass          # a missing file must not block the delete

    def _validate_data(self, node_type: str, data: dict[str, Any]) -> None:
        for key in ("metrics", "parameters", "environment", "dataset_roles"):
            if key in data and not isinstance(data[key], dict):
                raise ValueError(f"{key} must be a mapping of names to values")
        if node_type == "dataset":
            if "split" in data and data["split"] not in DATASET_SPLITS:
                raise ValueError(f"dataset split must be one of {', '.join(DATASET_SPLITS)}")
            if "data_ref" in data:
                _validate_data_ref(data["data_ref"])
        elif node_type == "experiment":
            if "mode" in data and data["mode"] not in EXPERIMENT_MODES:
                raise ValueError(f"experiment mode must be one of {', '.join(EXPERIMENT_MODES)}")
            if "status" in data and data["status"] not in EXPERIMENT_STATUSES:
                raise ValueError(f"experiment status must be one of {', '.join(EXPERIMENT_STATUSES)}")
        elif node_type == "artifact":
            if "kind" in data and data["kind"] not in ARTIFACT_KINDS:
                raise ValueError(f"artifact kind must be one of {', '.join(ARTIFACT_KINDS)}")
            if "artifact_ref" in data:
                _validate_data_ref(data["artifact_ref"])

    # ---------------------------------------------------------------- actions

    def add_action(
        self,
        title: str,
        details: str = "",
        category: str = "operation",
        parents: str | Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Record something you did. The first one becomes the project root."""
        return self.add_node(
            "action", title, self._resolve_parents(parents), summary=details, category=category
        )

    def add_note(
        self,
        title: str,
        details: str = "",
        parents: str | Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Record an observation hanging off the work that prompted it."""
        return self.add_node("note", title, self._resolve_parents(parents), summary=details)

    def get_action(self, action: str | int) -> dict[str, Any]:
        """Look an action up by its id (``act-001``) or list position."""
        if isinstance(action, int):
            try:
                return self.action_nodes[action]
            except IndexError:
                raise KeyError(f"action index {action} is out of range") from None
        return nodes_mod.require(self.nodes, action)

    def edit_action(
        self,
        action: str | int,
        title: str | None = None,
        details: str | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        """Edit an action in place and stamp its last-edited time."""
        entry = self.get_action(action)
        if title is None and details is None and category is None:
            raise ValueError("edit_action needs at least one of title, details, category")
        data = {"category": category} if category is not None else {}
        return self.edit_node(entry, title=title, summary=details, **data)

    @staticmethod
    def action_was_edited(action: dict[str, Any]) -> bool:
        return nodes_mod.was_edited(action)

    # --------------------------------------------------------------- datasets

    def latest_dataset(self, name: str) -> dict[str, Any] | None:
        """The newest version node for a dataset name."""
        versions = [node for node in self.dataset_versions if node["data"].get("name") == name]
        return max(versions, key=lambda node: node["data"].get("version", 0), default=None)

    def dataset_history(self, name: str) -> list[dict[str, Any]]:
        versions = [node for node in self.dataset_versions if node["data"].get("name") == name]
        return sorted(versions, key=lambda node: node["data"].get("version", 0))

    def add_dataset(
        self,
        name: str,
        data_ref: str,
        split: str = "train",
        note: str = "",
        parents: str | Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Register the next version of a dataset.

        Versions chain: the previous version is always a parent of the new one,
        so the history of a dataset is visible in the graph.
        """
        _validate_data_ref(data_ref)
        if split not in DATASET_SPLITS:
            raise ValueError(f"dataset split must be one of {', '.join(DATASET_SPLITS)}")
        previous = self.latest_dataset(name)
        version = previous["data"]["version"] + 1 if previous else 1

        if parents is None and previous is not None:
            resolved = [previous["id"]]
        else:
            resolved = self._resolve_parents(parents)
            if previous is not None and previous["id"] not in resolved:
                resolved = [previous["id"], *resolved]

        return self.add_node(
            "dataset", name, resolved, summary=note,
            name=name, version=version, split=split, data_ref=data_ref, changes=[],
        )

    def set_dataset(
        self,
        name: str,
        data_ref: str,
        note: str = "",
        derived_from: str | Sequence[str] | None = None,
        split: str = "train",
    ) -> dict[str, Any]:
        """Point a dataset at a reference, versioning it when the reference changes."""
        previous = self.latest_dataset(name)
        parents = None
        if derived_from is not None:
            parents = [
                (self.latest_dataset(parent) or {}).get("id", parent)
                for parent in nodes_mod.as_list(derived_from)
            ]
            if name in nodes_mod.as_list(derived_from):
                raise ValueError("a dataset cannot be derived from itself")

        if previous is not None and previous["data"]["data_ref"] == data_ref:
            updates: dict[str, Any] = {}
            if parents:
                merged = previous["parents"] + [p for p in parents if p not in previous["parents"]]
                updates["parents"] = merged
            return self.edit_node(previous, summary=note, **updates)

        return self.add_dataset(
            name, data_ref, split=previous["data"]["split"] if previous else split,
            note=note, parents=parents,
        )

    def log_dataset_change(self, name: str, change_type: str, details: str) -> dict[str, Any]:
        """Append to the change history of a dataset's newest version."""
        node = self.latest_dataset(name)
        if node is None:
            raise KeyError(f"dataset '{name}' not found")
        change = {"timestamp": _timestamp(), "change_type": change_type, "details": details}
        node["data"].setdefault("changes", []).append(change)
        node["updated_at"] = change["timestamp"]
        return change

    # ------------------------------------------------------------ experiments

    def _dataset_parents(
        self,
        dataset: str | None,
        datasets: dict[str, str] | None,
    ) -> tuple[list[str], dict[str, str]]:
        """Resolve dataset names or node ids to parents plus their roles."""
        wanted: dict[str, str] = {}
        if dataset is not None:
            wanted[dataset] = "train"
        for key, role in (datasets or {}).items():
            wanted[key] = role

        parents: list[str] = []
        roles: dict[str, str] = {}
        for key, role in wanted.items():
            node = self.latest_dataset(key) or nodes_mod.find(self.nodes, key)
            if node is None or node["type"] != "dataset":
                raise KeyError(f"dataset '{key}' not found")
            if node["id"] not in parents:
                parents.append(node["id"])
            roles[node["id"]] = role
        return parents, roles

    def _new_experiment(
        self,
        model_name: str,
        dataset: str | None,
        datasets: dict[str, str] | None,
        parents: str | Sequence[str] | None,
        mode: str,
        architecture: str,
        parameters: dict[str, Any] | None,
        notes: str,
        status: str,
        title: str | None,
    ) -> dict[str, Any]:
        if mode not in EXPERIMENT_MODES:
            raise ValueError(f"experiment mode must be one of {', '.join(EXPERIMENT_MODES)}")
        dataset_parents, roles = self._dataset_parents(dataset, datasets)
        # Omitting parents falls back to the root; passing an empty list is an
        # explicit "no origin", which the graph rules reject.
        if parents is None:
            extra = [] if dataset_parents else self._resolve_parents(None)
        else:
            extra = self._resolve_parents(parents)
        merged = dataset_parents + [p for p in extra if p not in dataset_parents]

        return self.add_node(
            "experiment", title or model_name, merged, summary=notes,
            mode=mode,
            model_name=model_name,
            architecture=architecture,
            parameters=_native_values(parameters),
            metrics={},
            status=status,
            duration_seconds=0.0,
            environment=_environment(),
            error="",
            dataset_roles=roles,
        )

    def log_into(self, node: str | dict[str, Any]) -> RunLogger:
        """Re-open a finished experiment to add parameters, metrics or artifacts.

        Returns the same handle :meth:`run` yields, so results measured after
        training — a later evaluation, a checkpoint you scored the next day —
        merge into the run instead of replacing what is already recorded.

        >>> run = writer.log_into("exp-001")
        >>> run.log_metrics(test_tag_acc=0.91)
        >>> writer.save()
        """
        entry = self.get_node(node)
        if entry["type"] != "experiment":
            raise ValueError(f"{entry['id']} is a {entry['type']} node, not an experiment")
        entry["data"].setdefault("parameters", {})
        entry["data"].setdefault("metrics", {})
        return RunLogger(self, entry)

    def add_experiment(
        self,
        model_name: str,
        parents: str | Sequence[str] | None = None,
        mode: str = "evaluation",
        dataset: str | None = None,
        datasets: dict[str, str] | None = None,
        metrics: dict[str, float] | None = None,
        parameters: dict[str, Any] | None = None,
        architecture: str = "",
        notes: str = "",
        title: str | None = None,
        status: str = "completed",
    ) -> dict[str, Any]:
        """Record an experiment you already have results for."""
        if status not in EXPERIMENT_STATUSES:
            raise ValueError(f"experiment status must be one of {', '.join(EXPERIMENT_STATUSES)}")
        node = self._new_experiment(
            model_name, dataset, datasets, parents, mode, architecture,
            parameters, notes, status, title,
        )
        node["data"]["metrics"] = _native_values(metrics)
        return node

    def add_training_run(
        self,
        model_name: str,
        dataset_name: str,
        metrics: dict[str, float],
        hyperparameters: dict[str, Any] | None = None,
        notes: str = "",
        parameters: dict[str, Any] | None = None,
        architecture: str = "",
        parents: str | Sequence[str] | None = None,
        mode: str = "training",
    ) -> dict[str, Any]:
        """Record a finished run. ``hyperparameters`` and ``parameters`` are merged."""
        merged = {**(hyperparameters or {}), **(parameters or {})}
        node = self._new_experiment(
            model_name, dataset_name, None, parents, mode, architecture,
            merged, notes, "completed", None,
        )
        node["data"]["metrics"] = _native_values(metrics)
        return node

    @contextmanager
    def run(
        self,
        model_name: str,
        dataset: str | None = None,
        parameters: dict[str, Any] | None = None,
        architecture: str = "",
        notes: str = "",
        autosave: bool | None = None,
        parents: str | Sequence[str] | None = None,
        datasets: dict[str, str] | None = None,
        mode: str = "training",
        title: str | None = None,
    ) -> Iterator[RunLogger]:
        """Track a training run, capturing timing, status and environment automatically.

        >>> with writer.run("lightgbm", "train", parameters={"learning_rate": 0.05}) as run:
        ...     run.log_metrics(pr_auc=0.71)

        The dataset given by name becomes a parent of the run, so every
        experiment records the data it came from. Pass ``parents`` to add the
        earlier experiments or actions this one builds on.
        """
        node = self._new_experiment(
            model_name, dataset, datasets, parents, mode, architecture,
            parameters, notes, "running", title,
        )
        saving = autosave or (autosave is None and self._root is not None)
        if saving:
            # Recorded as "running" now, so it shows up in the dashboard and
            # survives a kill or a crash that never reaches the lines below.
            try:
                self.save(self._root)
            except OSError as error:
                warnings.warn(f"could not record the start of {node['id']}: {error}", stacklevel=3)
        started = time.perf_counter()
        try:
            yield RunLogger(self, node)
        except BaseException as error:
            node["data"]["status"] = "failed"
            node["data"]["error"] = f"{type(error).__name__}: {error}"
            raise
        else:
            node["data"]["status"] = "completed"
        finally:
            node["updated_at"] = _timestamp()
            node["data"]["duration_seconds"] = round(time.perf_counter() - started, 3)
            if not any(item is node for item in self.nodes):
                # Deleted from the dashboard mid-run; the result is still wanted.
                if nodes_mod.find(self.nodes, node["id"]) is not None:
                    node["id"] = nodes_mod.next_node_id("experiment", self.nodes)
                self.nodes.append(node)
                _repair(self.nodes)
            if saving:
                self.save(self._root)

    # -------------------------------------------------------------- artifacts

    def add_artifact(
        self,
        name: str,
        artifact_ref: str,
        kind: str = "model",
        run_id: str | None = None,
        note: str = "",
        derived_from: str | Sequence[str] | None = None,
        parents: str | Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Register a deployable output and where it came from."""
        _validate_data_ref(artifact_ref)
        if kind not in ARTIFACT_KINDS:
            raise ValueError(f"artifact kind must be one of {', '.join(ARTIFACT_KINDS)}")

        resolved: list[str] = []
        if run_id:
            run = nodes_mod.find(self.nodes, run_id)
            if run is None or run["type"] != "experiment":
                raise KeyError(f"training run '{run_id}' not found")
            resolved.append(run_id)
        for parent in nodes_mod.as_list(derived_from):
            if parent == name:
                raise ValueError("an artifact cannot be derived from itself")
            match = next((node for node in self.artifact_nodes if node["title"] == parent), None)
            found = match["id"] if match else parent
            if nodes_mod.find(self.nodes, found) is None:
                raise KeyError(f"artifact '{parent}' not found")
            if found not in resolved:
                resolved.append(found)
        for parent in self._resolve_parents(parents) if parents is not None else []:
            if parent not in resolved:
                resolved.append(parent)
        if not resolved and parents is None:
            resolved = self._resolve_parents(None)

        existing = next((node for node in self.artifact_nodes if node["title"] == name), None)
        if existing is not None:
            merged = existing["parents"] + [p for p in resolved if p not in existing["parents"] and p != existing["id"]]
            updates: dict[str, Any] = {"artifact_ref": artifact_ref, "kind": kind}
            return self.edit_node(
                existing, summary=note or existing["summary"], parents=merged or None, **updates
            )

        return self.add_node(
            "artifact", name, resolved, summary=note, artifact_ref=artifact_ref, kind=kind,
        )

    # ------------------------------------------------------------ attachments

    def _attach(self, node: str | dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        entry = self.get_node(node)
        record["id"] = nodes_mod.next_attachment_id(entry)
        record["added_at"] = _timestamp()
        entry.setdefault("attachments", []).append(record)
        entry["updated_at"] = record["added_at"]
        return record

    def attach_link(self, node: str | dict[str, Any], url: str, label: str = "") -> dict[str, Any]:
        """Attach a hyperlink (paper, dashboard, model card) to a node."""
        scheme = urlparse(url.strip()).scheme.lower()
        if not scheme:
            raise ValueError("link attachment must be a URL with a scheme")
        if scheme in {"javascript", "data", "vbscript"}:      # would run when clicked
            raise ValueError(f"'{scheme}:' links cannot be attached")
        return self._attach(node, {"type": "link", "label": label or url, "href": url})

    def attach_path(self, node: str | dict[str, Any], path: str | Path, label: str = "") -> dict[str, Any]:
        """Attach a filesystem path, left where it is and openable from the dashboard."""
        text = str(path).strip()
        if not text:
            raise ValueError("path attachment must not be empty")
        return self._attach(node, {"type": "path", "label": label or text, "href": text})

    def attach_file(
        self,
        node: str | dict[str, Any],
        source_path: str | Path,
        label: str = "",
        root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Copy a picture, PDF or other file into the docs folder and attach it."""
        from .store import slug_for, store_attachment

        entry = self.get_node(node)
        source = Path(source_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"no file at {source}")
        data = source.read_bytes()
        root = root if root is not None else self._root
        stored = store_attachment(
            slug_for(self.project_name, root), entry["id"], source.name, data, root,
        )
        return self.attach_stored(entry, stored.name, len(data), label or source.name)

    def attach_stored(
        self,
        node: str | dict[str, Any],
        filename: str,
        size: int,
        label: str = "",
    ) -> dict[str, Any]:
        """Attach a file already written into the docs folder (used by uploads)."""
        return self._attach(node, {
            "type": attachment_type_for(filename),
            "label": label or filename,
            "filename": filename,
            "size": size,
            "href": "",
        })

    def remove_attachment(self, node: str | dict[str, Any], attachment_id: str) -> dict[str, Any]:
        """Detach a file or link; stored copies move to the trash."""
        from .store import delete_attachment, slug_for

        entry = self.get_node(node)
        attachments = entry.get("attachments", [])
        match = next((item for item in attachments if item.get("id") == attachment_id), None)
        if match is None:
            raise KeyError(f"attachment '{attachment_id}' not found on {entry['id']}")
        if match.get("filename"):
            delete_attachment(slug_for(self.project_name, self._root), entry["id"], match["filename"], self._root)
        attachments.remove(match)
        entry["updated_at"] = _timestamp()
        return match

    # ------------------------------------------------------------- comparison

    def compare(self, runs: Sequence[str | dict[str, Any]]) -> dict[str, Any]:
        """Put experiments side by side: what differed, and what it bought.

        Returns the union of their parameters and metrics, marking which
        parameters actually differ between the runs (the interesting ones) and
        which run holds the best value for each metric.
        """
        nodes = [self.get_node(run) for run in runs]
        wrong = [node["id"] for node in nodes if node["type"] != "experiment"]
        if wrong:
            raise ValueError(f"not an experiment: {', '.join(wrong)}")
        if len(nodes) < 2:
            raise ValueError("comparing takes at least two experiments")

        def union(key: str) -> list[str]:
            names: list[str] = []
            for node in nodes:
                for name in node["data"].get(key, {}):
                    if name not in names:
                        names.append(name)
            return names

        missing = object()
        parameters = []
        for name in union("parameters"):
            values = {n["id"]: n["data"].get("parameters", {}).get(name, missing) for n in nodes}
            present = [v for v in values.values() if v is not missing]
            parameters.append({
                "name": name,
                "values": {k: (None if v is missing else v) for k, v in values.items()},
                "absent": [k for k, v in values.items() if v is missing],
                # what makes these runs different from each other
                "differs": len(present) != len(nodes) or len({repr(v) for v in present}) > 1,
            })

        metrics = []
        for name in union("metrics"):
            values = {n["id"]: n["data"].get("metrics", {}).get(name) for n in nodes}
            scored = {k: v for k, v in values.items() if is_number(v)}
            lower = metric_is_lower_better(name)
            best = None
            if scored:
                best = (min if lower else max)(scored, key=lambda k: scored[k])
            metrics.append({
                "name": name, "values": values, "best": best, "lower_is_better": lower,
            })

        return {
            "runs": [
                {
                    "id": node["id"], "title": node["title"],
                    "mode": node["data"].get("mode", ""),
                    "status": node["data"].get("status", ""),
                    "duration_seconds": node["data"].get("duration_seconds", 0.0),
                    "created_at": node["created_at"],
                }
                for node in nodes
            ],
            "parameters": parameters,
            "metrics": metrics,
            "differing": [p["name"] for p in parameters if p["differs"]],
        }

    # ------------------------------------------------------------ evaluations

    def add_evaluation(
        self,
        report: dict[str, Any] | str | Path,
        name: str | None = None,
        link: bool = True,
    ) -> dict[str, Any]:
        """Store a benchmark report, from a dict or a JSON file on disk.

        Re-importing a report with the same name replaces it, so re-running a
        benchmark refreshes the table instead of stacking copies.
        """
        from . import evaluations as evals

        if isinstance(report, (str, Path)):
            stored = evals.load(report, name=name)
        else:
            stored = evals.normalise(report, name=name)

        existing = next((e for e in self.evaluations if e["name"] == stored["name"]), None)
        if existing is not None:
            # Before guessing links: one set by hand outranks a guess.
            evals.carry_over(existing, stored)
        if link:
            evals.link_models(stored, self.nodes)
        if existing is not None:
            stored["id"] = existing["id"]
            self.evaluations[self.evaluations.index(existing)] = stored
            return stored

        taken = {report["id"] for report in self.evaluations}
        index = len(self.evaluations) + 1
        while f"eval-{index:03d}" in taken:
            index += 1
        stored["id"] = f"eval-{index:03d}"
        self.evaluations.append(stored)
        return stored

    def get_evaluation(self, evaluation: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(evaluation, dict):
            return evaluation
        found = next((e for e in self.evaluations if e["id"] == evaluation
                      or e["name"] == evaluation), None)
        if found is None:
            raise KeyError(f"evaluation '{evaluation}' not found")
        return found

    def evaluation_table(self, evaluation: str | dict[str, Any]) -> dict[str, Any]:
        """The report with per-metric winners and bar positions worked out."""
        from . import evaluations as evals

        return evals.table(self.get_evaluation(evaluation))

    def set_evaluation_value(
        self,
        evaluation: str | dict[str, Any],
        model: str,
        metric: str,
        value: float | None,
    ) -> dict[str, Any]:
        """Record one score. ``metric`` is ``group.key``, or just ``key`` when ungrouped."""
        from . import evaluations as evals

        report = self.get_evaluation(evaluation)
        slots = {evals.slot_of(column) for column in report["columns"]}
        if metric not in slots:
            raise KeyError(f"'{metric}' is not a metric of {report['name']}")
        row = next((r for r in report["rows"] if r["key"] == model), None)
        if row is None:
            raise KeyError(f"'{model}' is not a model in {report['name']}")
        if value is None:
            row["scores"].pop(metric, None)
        else:
            if not is_number(value):
                raise ValueError(f"the score for '{metric}' must be a finite number")
            row["scores"][metric] = float(value)
        return row

    def add_evaluation_model(
        self,
        evaluation: str | dict[str, Any],
        key: str,
        label: str | None = None,
        node: str | None = None,
        scores: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Add a row — another model scored on the same criteria."""
        report = self.get_evaluation(evaluation)
        key = str(key).strip()
        if not key:
            raise ValueError("a model needs a key")
        if any(row["key"] == key for row in report["rows"]):
            raise ValueError(f"'{key}' is already in {report['name']}")
        if node is not None:
            self.get_node(node)               # fails loudly if the node is gone
        bad = [name for name, value in (scores or {}).items() if not is_number(value)]
        if bad:
            raise ValueError(f"scores must be finite numbers: {', '.join(bad)}")
        row = {"key": key, "label": str(label or key), "node": node,
               "scores": dict(scores or {}), "meta": {}, "manual": True}
        report["rows"].append(row)
        return row

    def add_evaluation_metric(
        self,
        evaluation: str | dict[str, Any],
        key: str,
        label: str | None = None,
        higher_is_better: bool | None = None,
        group: str = "",
    ) -> dict[str, Any]:
        """Add a column — another criterion to score against."""
        from . import evaluations as evals

        report = self.get_evaluation(evaluation)
        key = str(key).strip()
        if not key:
            raise ValueError("a metric needs a key")
        column = {
            "group": str(group or ""), "key": key,
            "label": str(label or key.replace("_", " ")),
            "higher_is_better": (not metric_is_lower_better(key)) if higher_is_better is None
                                else bool(higher_is_better),
            "manual": True,
        }
        if any(evals.slot_of(c) == evals.slot_of(column) for c in report["columns"]):
            raise ValueError(f"'{evals.slot_of(column)}' is already a metric of {report['name']}")
        report["columns"].append(column)
        return column

    def delete_evaluation(self, evaluation: str | dict[str, Any]) -> dict[str, Any]:
        report = self.get_evaluation(evaluation)
        self.evaluations.remove(report)
        return report

    # ---------------------------------------------------------------- utility

    def set_draft(self, text: str) -> str:
        """Replace the project's side note and stamp when it changed."""
        self.draft = str(text)
        self.draft_updated_at = _timestamp() if self.draft.strip() else ""
        return self.draft

    def add_utility(self, name: str, value: Any) -> None:
        self.utilities[name] = value

    def suggest_utilities(self) -> dict[str, list[str]]:
        # Lightweight utilities inspired by experiment-tracking MLOps tools.
        suggestions = {
            "experiment_hygiene": [
                "Define objective, dataset ref, and baseline metric before each run",
                "Track hyperparameters and random seed for reproducibility",
                "Record failure notes for unsuccessful experiments",
            ],
            "release_readiness": [
                "Document offline metric threshold and pass/fail outcome",
                "Link to model card, data quality report, and validation checklist",
                "Record deployment decision and rollback condition",
            ],
        }
        self.utilities["suggested_utilities"] = suggestions
        return suggestions

    # ------------------------------------------------------------------- i/o

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MLOpsWriter":
        """Load a document, upgrading it from any older schema on the way in.

        A document written by a *newer* version of this package is refused
        rather than silently mangled: loading it with today's field list would
        drop whatever that version added, and the next save would write the
        truncated result back over the original.
        """
        payload = dict(data)
        stored = payload.get("schema_version")
        # Documents predate the field in two ways: version 1 had flat
        # collections, and the first node-graph documents had `nodes` but no
        # version stamp yet.
        version = int(stored) if stored is not None else (2 if "nodes" in payload else 1)
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"project '{payload.get('project_name', '?')}' was written by a newer "
                f"version of mlops (schema {version}, this package understands "
                f"{SCHEMA_VERSION}) — upgrade mlops rather than saving over it"
            )
        if version < 2:
            payload["nodes"] = legacy_to_nodes(payload)
        if version < 3:
            payload.setdefault("evaluations", [])
        payload["schema_version"] = SCHEMA_VERSION

        fields = {f.name for f in dataclasses_fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in fields})

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_text(self) -> str:
        """The document exactly as it is written to disk."""
        return json.dumps(self.as_dict(), indent=2, default=_encode)

    def plain(self) -> dict[str, Any]:
        """The document as it reads back from disk: only JSON types."""
        return json.loads(self.to_text())

    def _remember(self, path: Path) -> None:
        """Note that this copy and the file at ``path`` now agree."""
        self._base = self.plain()
        self._base_path = path.resolve()

    def _adopt(self, document: dict[str, Any], renamed: dict[str, str]) -> None:
        """Take over a merged document, keeping node objects others hold on to.

        A :class:`RunLogger` writes into its node's dict, so nodes are updated in
        place instead of being swapped for new ones.
        """
        live = {renamed.get(node["id"], node["id"]): node for node in self.nodes}
        merged = []
        for node in document["nodes"]:
            target = live.get(node["id"], {})
            target.clear()
            target.update(node)
            merged.append(target)
        self.nodes[:] = _repair(merged)
        for name in ("objective", "utilities", "draft", "draft_updated_at", "evaluations"):
            setattr(self, name, document[name])

    def to_json(self, path: str | Path) -> None:
        """Write the document atomically.

        The project file is the only copy of the record, so it is never opened
        for truncation in place: a crash, a kill, or a full disk part-way
        through would leave a half-written file and lose everything. Instead the
        new content goes to a temporary file in the *same* directory — same
        filesystem, so the rename is atomic — is flushed to disk, and only then
        replaces the original in one indivisible step. A reader sees either the
        old document or the new one, never a torn mix.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(self.as_dict(), stream, indent=2, default=_encode)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def _tree_lines(self) -> list[str]:
        """The graph as an indented outline, deepest branch first."""
        depths = nodes_mod.depths(self.nodes)
        by_id = {node["id"]: node for node in self.nodes}
        children: dict[str, list[str]] = {node["id"]: [] for node in self.nodes}
        for node in self.nodes:
            for parent in node.get("parents", []):
                if parent in children:
                    children[parent].append(node["id"])

        lines: list[str] = []
        seen: set[str] = set()

        def walk(node_id: str, indent: int) -> None:
            node = by_id[node_id]
            label = f"[{node['id']}] {node['type']}: {node['title']}"
            if node_id in seen:
                lines.append(f"{'  ' * indent}- {label} (also above)")
                return
            seen.add(node_id)
            extra = ""
            if node["type"] == "dataset":
                extra = f" — v{node['data'].get('version', 1)} {node['data'].get('split', '')}"
            elif node["type"] == "experiment":
                extra = f" — {node['data'].get('mode', '')} / {node['data'].get('status', '')}"
            lines.append(f"{'  ' * indent}- {label}{extra}")
            for child in sorted(children[node_id], key=lambda item: depths.get(item, 0)):
                walk(child, indent + 1)

        for node in self.nodes:
            if not node.get("parents"):
                walk(node["id"], 0)
        for node in self.nodes:  # anything unreachable still gets listed
            if node["id"] not in seen:
                walk(node["id"], 0)
        return lines

    def to_markdown(self, path: str | Path) -> None:
        lines = [
            f"# {self.project_name}",
            "",
            f"- Created: {self.created_at}",
            f"- Objective: {self.objective or 'N/A'}",
            "",
            "## Tree",
            *self._tree_lines(),
            "",
            "## Actions",
        ]
        for action in self.action_nodes + self.note_nodes:
            edited = f" (edited {action['updated_at']})" if nodes_mod.was_edited(action) else ""
            category = action["data"].get("category", action["type"])
            lines.append(
                f"- [{action['created_at']}] **{action['title']}** ({category}): "
                f"{action['summary']}{edited}"
            )
        lines += ["", "## Datasets"]
        for dataset in self.dataset_versions:
            payload = dataset["data"]
            lines.append(
                f"- **{payload['name']}** v{payload['version']} ({payload['split']}): {payload['data_ref']}"
            )
            if dataset["summary"]:
                lines.append(f"  - note: {dataset['summary']}")
            for change in payload.get("changes", []):
                lines.append(f"  - [{change['timestamp']}] {change['change_type']}: {change['details']}")
        lines += ["", "## Training Runs"]
        for run in self.experiments:
            payload = run["data"]
            lines.append(
                f"- [{run['id']}] {payload['status']} {payload['mode']} model={payload['model_name']} "
                f"metrics={payload['metrics']}"
            )
            if payload.get("parameters"):
                lines.append(f"  - parameters: {payload['parameters']}")
            if payload.get("architecture"):
                lines.append(f"  - architecture: {payload['architecture']}")
            if payload.get("environment"):
                lines.append(f"  - environment: {payload['environment']}")
        lines += ["", "## Artifacts"]
        for artifact in self.artifact_nodes:
            lines.append(
                f"- **{artifact['title']}** ({artifact['data']['kind']}): {artifact['data']['artifact_ref']}"
            )
        lines += ["", "## Attachments"]
        for node in self.nodes:
            for attachment in node.get("attachments", []):
                target = attachment.get("href") or attachment.get("filename", "")
                lines.append(f"- [{node['id']}] {attachment['type']}: {attachment['label']} — {target}")
        lines += ["", "## Lineage"]
        for edge in self.graph()["edges"]:
            lines.append(f"- {edge['from']} --> {edge['to']}")
        if self.draft.strip():
            lines += ["", "## Side note", "", self.draft.rstrip()]
        lines += ["", "## Utilities"]
        for key, value in self.utilities.items():
            lines.append(f"- **{key}**: {value}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def save(self, root: str | Path | None = None) -> Path:
        """Save this project into the folder the web dashboard reads.

        Defaults to ``$MLOPS_DOCS`` when set, otherwise ``./mlops_docs``.
        """
        from .store import resolve_root, save_project

        path = save_project(self, root)
        self._root = resolve_root(root)
        return path
