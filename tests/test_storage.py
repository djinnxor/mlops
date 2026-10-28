"""Durability, locking, schema versioning, deletion and undo."""
import json
import multiprocessing
import os
import time

import pytest

from mlops import MLOpsWriter, load_project
from mlops.store import (
    delete_project,
    edit_project,
    history,
    project_lock,
    restore_project,
    trashed_projects,
    undo_project,
)
from mlops.writer import SCHEMA_VERSION


@pytest.fixture
def root(tmp_path):
    writer = MLOpsWriter(project_name="granite")
    writer.add_action("kickoff", "scope it")
    writer.add_dataset("train", "/data/train", parents="act-001")
    writer.save(tmp_path)
    return tmp_path


# ------------------------------------------------------------------ durability

def test_saving_is_atomic_and_leaves_no_debris(root):
    writer = load_project("granite", root)
    writer.add_action("second", "more", parents="act-001")
    writer.save(root)
    assert [p.name for p in root.glob("*.tmp")] == []
    assert json.loads((root / "granite.json").read_text())["nodes"][-1]["title"] == "second"


def test_a_failed_write_leaves_the_original_intact(root, monkeypatch):
    original = (root / "granite.json").read_text()
    writer = load_project("granite", root)
    writer.add_action("doomed", "", parents="act-001")

    def explode(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", explode)
    with pytest.raises(OSError):
        writer.save(root)

    # The document is untouched and no half-written temp file is left behind.
    assert (root / "granite.json").read_text() == original
    assert list(root.glob(".granite.json.*")) == []


# --------------------------------------------------------------------- locking

def _hold(path, seconds):
    from mlops.store import project_lock
    with project_lock("granite", path):
        time.sleep(seconds)


def test_a_second_process_waits_for_the_lock(root):
    worker = multiprocessing.Process(target=_hold, args=(str(root), 1.0))
    worker.start()
    time.sleep(0.25)
    started = time.monotonic()
    with project_lock("granite", root):
        waited = time.monotonic() - started
    worker.join()
    assert waited > 0.4, "the second acquirer should have waited for the first"


def test_the_lock_is_reentrant_within_one_process(root):
    with project_lock("granite", root):
        with project_lock("granite", root):      # would deadlock on a raw flock
            pass
    from mlops.store import _HELD
    assert _HELD == {}


def test_waiting_too_long_is_reported(root):
    worker = multiprocessing.Process(target=_hold, args=(str(root), 1.5))
    worker.start()
    time.sleep(0.25)
    with pytest.raises(TimeoutError, match="has been writing"):
        with project_lock("granite", root, timeout=0.3):
            pass
    worker.join()


def test_edit_project_loads_changes_and_saves_under_the_lock(root):
    with edit_project("granite", root) as writer:
        writer.add_action("via the context manager", "", parents="act-001")
    assert len(load_project("granite", root).nodes) == 3


# -------------------------------------------------------------- schema version

def test_documents_carry_their_schema_version(root):
    assert json.loads((root / "granite.json").read_text())["schema_version"] == SCHEMA_VERSION


def test_a_newer_schema_is_refused_rather_than_truncated(root):
    document = json.loads((root / "granite.json").read_text())
    document["schema_version"] = SCHEMA_VERSION + 1
    document["something_new"] = {"kept": True}
    (root / "granite.json").write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="newer version of mlops"):
        load_project("granite", root)


def test_a_version_one_document_is_upgraded_on_load(tmp_path):
    (tmp_path / "old.json").write_text(json.dumps({
        "project_name": "old",
        "actions": [{"title": "a", "details": "", "category": "x", "timestamp": "2026-01-01T00:00:00+00:00"}],
    }), encoding="utf-8")
    writer = load_project("old", tmp_path)
    assert writer.schema_version == SCHEMA_VERSION
    assert [n["type"] for n in writer.nodes] == ["action"]


# ------------------------------------------------------------ delete and undo

def test_deleting_a_node_reattaches_its_children(root):
    writer = load_project("granite", root)
    writer.add_experiment("m", parents="ds-001", mode="training")
    writer.save(root)

    with edit_project("granite", root) as w:
        w.delete_node("ds-001")
    nodes = {n["id"]: n["parents"] for n in load_project("granite", root).nodes}
    assert "ds-001" not in nodes
    assert nodes["exp-001"] == ["act-001"]      # the gap closed


def test_undo_restores_the_previous_version(root):
    before = len(load_project("granite", root).nodes)
    with edit_project("granite", root) as writer:
        writer.add_action("oops", "", parents="act-001")
    assert len(load_project("granite", root).nodes) == before + 1

    undo_project("granite", root)
    assert len(load_project("granite", root).nodes) == before


def test_undo_is_itself_undoable(root):
    with edit_project("granite", root) as writer:
        writer.add_action("keep me", "", parents="act-001")
    after_add = len(load_project("granite", root).nodes)

    undo_project("granite", root)
    undo_project("granite", root)               # undo the undo
    assert len(load_project("granite", root).nodes) == after_add


def test_undo_without_history_says_so(tmp_path):
    MLOpsWriter(project_name="fresh").to_json(tmp_path / "fresh.json")
    with pytest.raises(LookupError, match="no earlier version"):
        undo_project("fresh", tmp_path)


def test_history_is_capped(root):
    from mlops.store import HISTORY_DEPTH
    for index in range(HISTORY_DEPTH + 6):
        with edit_project("granite", root) as writer:
            writer.add_action(f"step {index}", "", parents="act-001")
    assert len(history("granite", root)) <= HISTORY_DEPTH


def test_deleting_a_project_trashes_it_and_it_can_come_back(root):
    delete_project("granite", root)
    assert not (root / "granite.json").exists()
    assert len(trashed_projects(root)) == 1

    restore_project("granite", root)
    assert (root / "granite.json").exists()
    assert load_project("granite", root).project_name == "granite"


def test_restoring_over_a_live_project_is_refused(root):
    delete_project("granite", root)
    MLOpsWriter(project_name="granite").save(root)      # a new one took the name
    with pytest.raises(FileExistsError):
        restore_project("granite", root)
