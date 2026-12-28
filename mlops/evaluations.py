"""Evaluation reports: several models scored on the same set of criteria.

A report is whatever a benchmark produced — the metrics it measured, which way
each one points, and one score per model per metric. Nothing here knows what
"tag accuracy" or "cer" means: the *report* declares its own metrics, so a
different project with a different benchmark drops in unchanged.

The shape read here is deliberately forgiving. Metrics may be grouped::

    "metrics": {"structure": {"cer": {"label": "…", "higher_is_better": false}}}

or flat::

    "metrics": {"cer": {"label": "…", "higher_is_better": false}}

and a model's scores may mirror the grouping or be flat. Anything else at the
top level (a labels file, a page count) is kept as metadata and shown as-is.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from .nodes import timestamp as _timestamp
from .utils import is_number, metric_is_lower_better

# Top-level keys that mean something specific; everything else becomes metadata.
RESERVED = {"schema", "generated_at", "metrics", "models", "name"}


def slot_of(column: dict[str, Any]) -> str:
    """The key a column's scores are stored under."""
    return f"{column['group']}.{column['key']}" if column["group"] else column["key"]


def _is_group(value: Any) -> bool:
    """A group maps names to metric definitions; a definition maps to scalars."""
    return (
        isinstance(value, dict)
        and bool(value)
        and all(isinstance(inner, dict) for inner in value.values())
    )


def _metric(key: str, definition: Any, group: str) -> dict[str, Any]:
    definition = definition if isinstance(definition, dict) else {}
    direction = definition.get("higher_is_better")
    if direction is None:
        # Not declared, so fall back to what the name suggests.
        direction = not metric_is_lower_better(key)
    return {
        "group": group,
        "key": key,
        "label": str(definition.get("label") or key.replace("_", " ")),
        "higher_is_better": bool(direction),
    }


def read_metrics(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a report's metric declarations, grouped or not, in order."""
    columns: list[dict[str, Any]] = []
    for key, value in (raw.get("metrics") or {}).items():
        if _is_group(value):
            for name, definition in value.items():
                columns.append(_metric(name, definition, key))
        else:
            columns.append(_metric(key, value, ""))
    return columns


def read_scores(model: dict[str, Any], columns: list[dict[str, Any]]) -> dict[str, Any]:
    """Pull one model's scores out, whether they are nested by group or flat."""
    scores: dict[str, Any] = {}
    for column in columns:
        slot = slot_of(column)
        nested = model.get(column["group"]) if column["group"] else None
        value = None
        if isinstance(nested, dict) and column["key"] in nested:
            value = nested[column["key"]]
        elif column["key"] in model:
            value = model[column["key"]]
        if is_number(value):
            scores[slot] = value
    return scores


def normalise(
    raw: dict[str, Any],
    *,
    name: str | None = None,
    source: str = "",
) -> dict[str, Any]:
    """Turn a benchmark's own JSON into the report shape stored in a project."""
    if not isinstance(raw, dict):
        raise ValueError("an evaluation report must be a JSON object")
    columns = read_metrics(raw)
    if not columns:
        raise ValueError("the report declares no metrics")
    models = raw.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("the report lists no models")

    known = {name for column in columns for name in (slot_of(column), column["key"])}
    groups = {column["group"] for column in columns}

    rows = []
    for key, model in models.items():
        model = model if isinstance(model, dict) else {}
        rows.append({
            "key": str(key),
            "label": str(model.get("label") or key),
            "node": None,                      # linked to an experiment node later
            "scores": read_scores(model, columns),
            "meta": {k: v for k, v in model.items() if k not in groups and k not in known},
        })

    return {
        "id": "",                              # assigned when added to a project
        "name": str(name or raw.get("name") or Path(source).stem or "evaluation"),
        "schema": str(raw.get("schema", "")),
        "generated_at": str(raw.get("generated_at", "")),
        "source": source,
        "imported_at": _timestamp(),
        "meta": {k: v for k, v in raw.items() if k not in RESERVED},
        "columns": columns,
        "rows": rows,
    }


def load(path: str | Path, name: str | None = None) -> dict[str, Any]:
    """Read a benchmark's JSON file from disk."""
    target = Path(str(path)).expanduser()
    raw = json.loads(target.read_text(encoding="utf-8"))
    return normalise(raw, name=name, source=str(target))


def carry_over(previous: dict[str, Any], report: dict[str, Any]) -> None:
    """Keep what was linked or added by hand when a report is imported again."""
    slots = {slot_of(column) for column in report["columns"]}
    added = [c for c in previous["columns"] if c.get("manual") and slot_of(c) not in slots]
    report["columns"] += added
    old_rows = {row["key"]: row for row in previous["rows"]}
    for row in report["rows"]:
        old = old_rows.pop(row["key"], None)
        if old is None:
            continue
        row["node"] = old.get("node")
        for slot in map(slot_of, added):
            if slot in old["scores"]:
                row["scores"][slot] = old["scores"][slot]
    report["rows"] += [row for row in old_rows.values() if row.get("manual")]


def link_models(report: dict[str, Any], nodes: list[dict[str, Any]]) -> int:
    """Best-effort match of each model to the experiment node that produced it.

    Benchmarks tend to name models after the run — ``"002"`` for ``exp-002``, or
    the node id outright — so the match is by id, then by the digits in the id.
    A wrong link silently misattributes results, so the fallback to titles is
    deliberately timid: whole words only, and never for a key short enough to
    appear by accident ("base" must not claim "base only model on …"). Anything
    ambiguous is left for you to link by hand.
    """
    experiments = [node for node in nodes if node.get("type") == "experiment"]
    linked = 0
    for row in report["rows"]:
        if row.get("node"):
            continue
        key = row["key"].strip().lower()
        if not key:
            continue
        candidates = [n for n in experiments if n["id"].lower() == key]
        if not candidates:
            digits = re.sub(r"\D", "", key)
            if digits:
                candidates = [n for n in experiments if re.sub(r"\D", "", n["id"]) == digits]
        if not candidates and len(key) >= 5:
            word = re.compile(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])")
            candidates = [n for n in experiments if word.search(n["title"].lower())]
        if len(candidates) == 1:
            row["node"] = candidates[0]["id"]
            linked += 1
    return linked


def table(report: dict[str, Any]) -> dict[str, Any]:
    """Add the per-metric comparison: which models won, and how each one sits.

    ``share`` places a value between the column's worst (0) and best (1) in the
    direction that metric points, so a bar can be drawn without the dashboard
    needing to know what the metric means.
    """
    columns = report["columns"]
    rows = []
    best_by_slot: dict[str, float] = {}
    spread: dict[str, tuple[float, float]] = {}

    for column in columns:
        slot = slot_of(column)
        values = [r["scores"][slot] for r in report["rows"] if is_number(r["scores"].get(slot))]
        if not values:
            continue
        pick = max if column["higher_is_better"] else min
        best_by_slot[slot] = pick(values)
        spread[slot] = (min(values), max(values))

    for row in report["rows"]:
        cells = []
        for column in columns:
            slot = slot_of(column)
            value = row["scores"].get(slot)
            share = None
            if is_number(value):
                low, high = spread[slot]
                if high == low:
                    share = 1.0
                else:
                    position = (value - low) / (high - low)
                    share = position if column["higher_is_better"] else 1 - position
            cells.append({
                "slot": slot,
                "value": value,
                "best": is_number(value) and value == best_by_slot[slot],   # ties share it
                "share": share,
            })
        cells_won = sum(1 for cell in cells if cell["best"])
        rows.append({**row, "cells": cells, "wins": cells_won})

    return {
        "id": report["id"], "name": report["name"], "schema": report["schema"],
        "generated_at": report["generated_at"], "imported_at": report["imported_at"],
        "source": report["source"], "meta": report["meta"],
        "columns": columns, "rows": rows,
    }
