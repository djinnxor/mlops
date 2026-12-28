"""The research map: sources, topics, and how each source used each topic.

The data is one JSON file per map in ``<docs root>/research/``. It sits in a
subfolder so that the project store never mistakes it for an ML project.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .store import resolve_root

DEFAULT_MAP = "smolvla-camera"
EFFECTS = {"up", "down", "flat", "info"}
STATUSES = {"open", "mixed", "strong", "one"}


def research_path(name: str = DEFAULT_MAP, root: str | Path | None = None) -> Path:
    if not name or Path(name).name != name or name.startswith("."):
        raise ValueError(f"Not a valid map name: {name!r}")
    return resolve_root(root) / "research" / f"{name}.json"


def load_research(name: str = DEFAULT_MAP, root: str | Path | None = None) -> dict[str, Any] | None:
    """The map as a dict, or None if there is no such file."""
    path = research_path(name, root)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    problems = find_problems(data)
    if problems:
        raise ValueError(f"{path.name}: " + "; ".join(problems[:5]))
    return data


def find_problems(data: Any) -> list[str]:
    """Everything that would break the page or point at something missing."""
    if not isinstance(data, dict):
        return ["the file must hold one JSON object"]
    lists = ("themes", "topics", "papers", "links", "tradeoff", "claims", "tests")
    missing = [key for key in lists if not isinstance(data.get(key), list)]
    if missing:
        return [f"missing list: {key}" for key in missing]

    problems: list[str] = []
    ids: dict[str, set[str]] = {}
    for key in ("themes", "topics", "papers"):
        seen = [item.get("id") for item in data[key]]
        ids[key] = set(seen)
        problems += [f"duplicate id in {key}: {i}" for i in sorted({str(i) for i in seen if seen.count(i) > 1})]

    def check(kind: str, value: Any, where: str) -> None:
        if value not in ids[kind]:
            problems.append(f"{where} points at unknown {kind[:-1]} {value!r}")

    for topic in data["topics"]:
        check("themes", topic.get("theme"), f"topic {topic.get('id')}")
    for number, link in enumerate(data["links"], 1):
        where = f"link {number}"
        check("papers", link.get("p"), where)
        check("topics", link.get("t"), where)
        if link.get("v") not in EFFECTS:
            problems.append(f"{where} has unknown effect {link.get('v')!r}")
        if not link.get("src"):
            problems.append(f"{where} does not say where in the paper it comes from")
    for point in data["tradeoff"]:
        check("papers", point.get("p"), f"trade-off {point.get('name')}")
    for claim in data["claims"]:
        where = f"claim {claim.get('t')!r}"
        if claim.get("s") not in STATUSES:
            problems.append(f"{where} has unknown status {claim.get('s')!r}")
        for paper in claim.get("ev", []):
            check("papers", paper, where)
        for topic in claim.get("topics", []):
            check("topics", topic, where)
    for test in data["tests"]:
        for topic in test.get("topics", []):
            check("topics", topic, f"test {test.get('w')}")
    return problems
