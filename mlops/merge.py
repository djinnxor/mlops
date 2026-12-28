"""Three-way merge, so two people editing one project both keep their work.

A training script can hold a project in memory for hours while the dashboard
edits the same file. When the script saves, its copy is out of date: writing it
as-is would erase the dashboard's edits. Instead the save compares three
versions - the document as this writer last saw it (``base``), the writer's copy
(``ours``) and the file on disk (``theirs``) - and keeps the changes from both.
Only where both changed the same field to different values does ``ours`` win.
"""

from __future__ import annotations

import json
from typing import Any

from . import nodes as nodes_mod

MISSING = object()


def same(a: Any, b: Any) -> bool:
    if a is MISSING or b is MISSING:
        return a is b
    # The dump comparison makes NaN equal to itself.
    return a == b or json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _identity(item: dict[str, Any]) -> Any:
    """What makes a list entry the same entry in two versions, or ``None``."""
    if item.get("id"):
        return item["id"]
    return (item.get("group", ""), item["key"]) if "key" in item else None


def _keyed(items: Any) -> dict[Any, Any] | None:
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        return None
    keyed = {_identity(item): item for item in items}
    return keyed if None not in keyed and len(keyed) == len(items) else None


def merge(base: Any, ours: Any, theirs: Any) -> Any:
    """Combine two edits of ``base``; returns ``MISSING`` for a deletion."""
    if same(ours, theirs) or same(theirs, base):
        return ours
    if same(ours, base):
        return theirs
    if ours is MISSING or theirs is MISSING:       # deleted on one side, edited on the other
        return theirs if ours is MISSING else ours
    if isinstance(ours, dict) and isinstance(theirs, dict):
        return _merge_keys(base if isinstance(base, dict) else {}, ours, theirs)
    if isinstance(ours, list) and isinstance(theirs, list):
        return _merge_lists(base if isinstance(base, list) else [], ours, theirs)
    return ours


def _merge_keys(base: dict, ours: dict, theirs: dict) -> dict:
    merged = {}
    for key in [*theirs, *(k for k in ours if k not in theirs)]:
        value = merge(base.get(key, MISSING), ours.get(key, MISSING), theirs.get(key, MISSING))
        if value is not MISSING:
            merged[key] = value
    if "updated_at" in ours and "updated_at" in theirs:
        merged["updated_at"] = max(ours["updated_at"], theirs["updated_at"])
    return merged


def _merge_lists(base: list, ours: list, theirs: list) -> list:
    keyed = [_keyed(items) for items in (base, ours, theirs)]
    if all(k is not None for k in keyed):
        return list(_merge_keys(*keyed).values())
    # Plain lists that both sides appended to (parents, dataset changes).
    size = len(base)
    if ours[:size] == base and theirs[:size] == base:
        return theirs + [item for item in ours[size:] if item not in theirs[size:]]
    return ours


def _fresh_id(old: str, taken: set[str]) -> str:
    prefix = old.rsplit("-", 1)[0]
    index = 1
    while f"{prefix}-{index:03d}" in taken:
        index += 1
    return f"{prefix}-{index:03d}"


def _clashes(base: list, ours: list, theirs: list) -> dict[str, str]:
    """New ids for entries both sides created independently under one id."""
    known = {item["id"] for item in base}
    added = {item["id"]: item for item in theirs if item["id"] not in known}
    taken = known | {item["id"] for item in ours} | {item["id"] for item in theirs}
    renamed = {}
    for item in ours:
        other = added.get(item["id"])
        if other is not None and not same(item, other):
            renamed[item["id"]] = _fresh_id(item["id"], taken)
            taken.add(renamed[item["id"]])
    return renamed


def _rename_nodes(document: dict[str, Any], renamed: dict[str, str]) -> None:
    for node in document["nodes"]:
        node["id"] = renamed.get(node["id"], node["id"])
        node["parents"] = [renamed.get(p, p) for p in node["parents"]]
        roles = node["data"].get("dataset_roles")
        if roles:
            node["data"]["dataset_roles"] = {renamed.get(k, k): v for k, v in roles.items()}
    for report in document.get("evaluations", []):
        for row in report["rows"]:
            row["node"] = renamed.get(row.get("node"), row.get("node"))


def _rename_entries(base: list, ours: list, theirs: list) -> None:
    renamed = _clashes(base, ours, theirs)
    for item in ours:
        item["id"] = renamed.get(item["id"], item["id"])


def _close_gaps(merged: list[dict], base: list[dict]) -> None:
    """Hang nodes whose parent the other side deleted on that parent's parents."""
    present = {node["id"] for node in merged}
    before = {node["id"]: node["parents"] for node in base}

    def resolve(parent: str, seen: frozenset[str]) -> list[str]:
        if parent in present or parent in seen:
            return [parent] if parent in present else []
        return [p for up in before.get(parent, []) for p in resolve(up, seen | {parent})]

    for node in merged:
        parents = [p for parent in node["parents"] for p in resolve(parent, frozenset())]
        node["parents"] = [p for p in dict.fromkeys(parents) if p != node["id"]]


def merge_documents(
    base: dict[str, Any], ours: dict[str, Any], theirs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Merge whole project documents. Returns the result and our renamed node ids."""
    renamed = _clashes(base["nodes"], ours["nodes"], theirs["nodes"])
    _rename_nodes(ours, renamed)
    _rename_entries(base["evaluations"], ours["evaluations"], theirs["evaluations"])
    base_nodes = {node["id"]: node for node in base["nodes"]}
    their_nodes = {node["id"]: node for node in theirs["nodes"]}
    for node in ours["nodes"]:
        if node["id"] in their_nodes:
            _rename_entries(base_nodes.get(node["id"], {}).get("attachments", []),
                            node["attachments"], their_nodes[node["id"]]["attachments"])

    merged = merge(base, ours, theirs)
    _close_gaps(merged["nodes"], base["nodes"])
    if any(node["id"] in nodes_mod.ancestors(merged["nodes"], node["id"]) for node in merged["nodes"]):
        # Two re-parentings that are fine alone can form a loop together.
        for node in merged["nodes"]:
            if node["id"] in their_nodes:
                node["parents"] = list(their_nodes[node["id"]]["parents"])
        _close_gaps(merged["nodes"], base["nodes"])
    return merged, renamed
