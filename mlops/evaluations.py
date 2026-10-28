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

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from .utils import metric_is_lower_better

# Top-level keys that mean something specific; everything else becomes metadata.
RESERVED = {"schema", "generated_at", "metrics", "models", "name"}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        slot = f"{column['group']}.{column['key']}" if column["group"] else column["key"]
        nested = model.get(column["group"]) if column["group"] else None
        value = None
        if isinstance(nested, dict) and column["key"] in nested:
            value = nested[column["key"]]
        elif column["key"] in model:
            value = model[column["key"]]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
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

    known = {f"{c['group']}.{c['key']}" if c["group"] else c["key"] for c in columns}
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


def slot_of(column: dict[str, Any]) -> str:
    return f"{column['group']}.{column['key']}" if column["group"] else column["key"]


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
    """Add the per-metric comparison: which model won, and how each one sits.

    ``share`` places a value between the column's worst (0) and best (1) in the
    direction that metric points, so a bar can be drawn without the dashboard
    needing to know what the metric means.
    """
    columns = report["columns"]
    rows = []
    best_by_slot: dict[str, str] = {}
    spread: dict[str, tuple[float, float]] = {}

    for column in columns:
        slot = slot_of(column)
        values = {r["key"]: r["scores"][slot] for r in report["rows"] if slot in r["scores"]}
        if not values:
            continue
        pick = max if column["higher_is_better"] else min
        best_by_slot[slot] = pick(values, key=lambda k: values[k])
        spread[slot] = (min(values.values()), max(values.values()))

    for row in report["rows"]:
        cells = []
        for column in columns:
            slot = slot_of(column)
            value = row["scores"].get(slot)
            share = None
            if value is not None and slot in spread:
                low, high = spread[slot]
                if high == low:
                    share = 1.0
                else:
                    position = (value - low) / (high - low)
                    share = position if column["higher_is_better"] else 1 - position
            cells.append({
                "slot": slot,
                "value": value,
                "best": best_by_slot.get(slot) == row["key"] and value is not None,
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
